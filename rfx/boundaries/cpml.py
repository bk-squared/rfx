"""Convolutional Perfectly Matched Layer (CPML) absorbing boundary.

Implements the stretched-coordinate PML formulation with auxiliary
differential equation (ADE) update. Supports CFS-CPML with κ stretching
for improved evanescent wave absorption.

Standard CPML:  s(ω) = 1 + σ/(jω)
CFS-CPML:       s(ω) = κ + σ/(α + jω)

When kappa_max=1.0 (default), the CFS-CPML reduces exactly to standard CPML.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.errors import ConcretizationTypeError

from rfx.core.yee import EPS_0, MU_0, si_value_eps_r_grad, h_neighbor
from rfx.boundaries._cpml_slab import ALL_FACES, selected_faces, slab_neighbor, apply_ordered, face_windows, owned_psi, store_psi, cpml_grid_metadata
from rfx.core.jax_utils import eager_setup, holds_everywhere, is_plain_call, is_tracer, setup_zeros


class CPMLParams(NamedTuple):
    """CPML profile parameters for one axis direction.

    ``alpha`` is the complex-frequency shift of the CPML profile. ``kappa`` of
    ``None`` is a coordinate that is not stretched (:func:`without_unit_kappa`).
    """

    sigma: jnp.ndarray
    kappa: jnp.ndarray | None
    alpha: jnp.ndarray
    b: jnp.ndarray
    c: jnp.ndarray


class CPMLAxisParams(NamedTuple):
    """Per-face CPML profiles (6 faces) for anisotropic grids.

    The ``x`` / ``y`` profiles have explicit
    ``x_lo`` / ``x_hi`` / ``y_lo`` / ``y_hi`` fields.
    The hi-face profile arrays are pre-flipped so the scan body no longer
    calls ``jnp.flip`` at every step.

    On uniform grids the six profiles are computed from the same
    ``(dt, dx)`` input so their (σ, κ, α) arrays are identical up to
    the hi-face flip. On non-uniform z the z-lo and z-hi faces already
    use independent cell sizes.

    Cell sizes are stored as Python floats (not traced) so they
    can be used inside JIT-compiled scan bodies.

    ``magnetic`` contains separately sampled half-cell profiles. Its high
    faces are not simple reversals of its low faces because both are
    applied in the existing integer-indexed face buffers. Legacy explicit
    constructors may omit it. One-active-layer faces retain their legacy
    single-sample coefficients; stagger-matching claims require >=2 layers.
    """
    x_lo: CPMLParams
    x_hi: CPMLParams
    y_lo: CPMLParams
    y_hi: CPMLParams
    z_lo: CPMLParams
    z_hi: CPMLParams
    dx_x_lo: float = 0.0
    dx_x_hi: float = 0.0
    dx_y_lo: float = 0.0
    dx_y_hi: float = 0.0
    dz_lo: float = 0.0
    dz_hi: float = 0.0
    magnetic: CPMLAxisParams | None = None


class CPMLState(NamedTuple):
    """Auxiliary CPML fields (psi) for all six faces.

    Single-device ``init_cpml`` stores each slab in field (x, y, z) order.
    Distributed initializers allocate their own derivative/component/remaining
    axis layout for the distributed kernels; their states are not interchangeable.
    """

    psi_ex_ylo: jnp.ndarray
    psi_ex_yhi: jnp.ndarray
    psi_ex_zlo: jnp.ndarray
    psi_ex_zhi: jnp.ndarray
    psi_ey_xlo: jnp.ndarray
    psi_ey_xhi: jnp.ndarray
    psi_ey_zlo: jnp.ndarray
    psi_ey_zhi: jnp.ndarray
    psi_ez_xlo: jnp.ndarray
    psi_ez_xhi: jnp.ndarray
    psi_ez_ylo: jnp.ndarray
    psi_ez_yhi: jnp.ndarray
    psi_hx_ylo: jnp.ndarray
    psi_hx_yhi: jnp.ndarray
    psi_hx_zlo: jnp.ndarray
    psi_hx_zhi: jnp.ndarray
    psi_hy_xlo: jnp.ndarray
    psi_hy_xhi: jnp.ndarray
    psi_hy_zlo: jnp.ndarray
    psi_hy_zhi: jnp.ndarray
    psi_hz_xlo: jnp.ndarray
    psi_hz_xhi: jnp.ndarray
    psi_hz_ylo: jnp.ndarray
    psi_hz_yhi: jnp.ndarray




PEAK_SHIFT = 0.05
PEAK_SHIFT_BAND_HZ = 1e9


def band_peak_shift(freq_max, dtype=None) -> float:
    """Peak frequency shift alpha (S/m) of the absorber for a model up to ``freq_max``.

    Well below alpha / (2 pi eps_0), 0.9 GHz for 0.05 S/m, the stretched layer
    stops absorbing. Below 1 GHz the shift therefore follows ``freq_max``, so
    a model at 100 MHz has the absorber of the same model at 1 GHz, scaled.
    A traced ``freq_max`` keeps its derivative, which is zero from 1 GHz on, and computes in ``dtype`` where given.
    """
    try:
        if freq_max is None or freq_max >= PEAK_SHIFT_BAND_HZ:
            return PEAK_SHIFT
    except ConcretizationTypeError:
        return jnp.where(freq_max >= PEAK_SHIFT_BAND_HZ, PEAK_SHIFT,
                         PEAK_SHIFT * _in_dtype(freq_max, dtype) / PEAK_SHIFT_BAND_HZ)
    return PEAK_SHIFT * _in_dtype(freq_max, dtype) / PEAK_SHIFT_BAND_HZ


def _in_dtype(value, dtype):
    """A traced number in ``dtype``; a concrete one as a Python float, which leaves the result's dtype alone."""
    return jnp.asarray(value, dtype=dtype) if is_tracer(value) else float(value)


def _declared_stretch(grid):
    """The grid's largest stretch; ``None`` and 0 stand for 1, also where a transform hides the value."""
    declared = getattr(grid, "kappa_max", None)
    try:
        return declared or 1.0
    except ConcretizationTypeError:
        return jnp.where(declared == 0, 1.0, declared)


def _cpml_profile(
    n_layers: int,
    dt,
    dx,
    order: int = 3,
    kappa_max: float = 1.0,
    R_asymptotic: float = 1e-15,
    sample_offset: float = 0.0,
    *,
    dtype,
    sigma_max: float | None = None,
    alpha_max: float = PEAK_SHIFT,
) -> CPMLParams:
    """Compute graded CPML profile using polynomial grading.

    Traced dt or dx (mesh as a design variable), stretch or peak shift stays in-trace and is converted to
    the coefficient dtype before the first operation. A concrete grid computes in float64 numpy and casts
    to the coefficient dtype at the CPMLParams boundary, so CPMLParams stays a
    constant pytree under JIT.

    Parameters
    ----------
    n_layers : int
        Number of CPML layers.
    dt : float
        Timestep (seconds).
    dx : float
        Cell size (meters).
    order : int
        Polynomial grading order.  Default 3 (cubic).
    kappa_max : float
        Maximum κ stretching parameter. 1.0 = standard CPML (no stretching).
        Values > 1 improve evanescent wave absorption.
    R_asymptotic : float
        Target asymptotic reflection coefficient.  σ_max is derived from
        this value using the Meep formula:
        ``σ_max = -ln(R) * (m+1) / (2 * η * d)``
        where ``d = n_layers * dx``.  Default 1e-15 (matching Meep).
    sample_offset : float
        Offset in cell units from the integer E sample. H uses +0.5 on
        low faces and -0.5 before high-face reversal. Zero preserves the
        original E profile exactly. Single-sample legacy profiles are
        unchanged because they have no resolved grading interval.
    sigma_max : float, optional
        Peak conductivity in S/m, including any kappa scaling. If supplied,
        use it directly instead of deriving it from R_asymptotic. This keeps
        finite conductivities representable even when the implied reflection
        target is below the floating-point range.
    alpha_max : float, optional
        Peak frequency shift in S/m, reached at the interior end of the layer.

    Index 0 is the outer boundary of a low face, where sigma is largest, and a high face uses the profile reversed.
    """

    traced = any(map(is_tracer, (dt, dx, sigma_max, kappa_max, alpha_max)))
    xp = jnp if traced else np
    work_dtype = dtype if traced else np.float64
    if traced:
        dt, dx, kappa_max, alpha_max = (_in_dtype(value, dtype) for value in (dt, dx, kappa_max, alpha_max))
        sigma_max = None if sigma_max is None else _in_dtype(sigma_max, dtype)

    eta = float(np.sqrt(MU_0 / EPS_0))
    d = n_layers * dx
    if sigma_max is None:
        sigma_max = -float(np.log(R_asymptotic)) * (order + 1) / (2.0 * eta * d)
        sigma_max = sigma_max * kappa_max

    rho = 1.0 - xp.arange(n_layers, dtype=work_dtype) / max(n_layers - 1, 1)
    if sample_offset != 0.0 and n_layers > 1:
        rho = xp.clip(
            (n_layers - 1 - xp.arange(n_layers, dtype=work_dtype) - sample_offset)
            / max(n_layers - 1, 1), 0.0, 1.0,
        )
    sigma = sigma_max * rho**order
    kappa = 1.0 + (kappa_max - 1.0) * rho**order
    alpha = alpha_max * (1.0 - rho)

    denom = sigma * kappa + kappa**2 * alpha
    exponent = -(sigma / kappa + alpha) * dt / EPS_0
    b = xp.exp(exponent)
    decay = xp.where(exponent > -1.0, xp.expm1(exponent), b - 1.0) if traced else b - 1.0
    c = xp.where(denom > 1e-30, sigma * decay / denom, 0.0)

    profile = sigma, kappa, alpha, b, c
    if not traced:
        profile = tuple(np.asarray(values, dtype=dtype) for values in profile)
    return eager_setup(lambda xp, *profile: CPMLParams(*(xp.asarray(values, dtype=dtype) for values in profile)), *profile)


def _stretches(*profiles):
    """Whether the kappa term is formed: not where :func:`without_unit_kappa` found it to be zero."""
    return any(p.kappa is not None for p in profiles)


_PROFILE_NAMES = tuple(f"{axis}_{side}" for axis in "xyz" for side in ("lo", "hi"))


def _unit_profile(kappa):
    return kappa.dtype == jnp.float32 and holds_everywhere(kappa, 1.0)


def unit_kappa(params):
    """Require concrete unit stretch on all six electric and all available magnetic profiles."""
    if not isinstance(params, CPMLAxisParams):
        return False
    return all(k is not None and _unit_profile(k)
               for profiles in (params, params.magnetic) if profiles is not None
               for k in (getattr(profiles, name).kappa for name in _PROFILE_NAMES))


def omit_kappa(params):
    """Drop the zero correction on a set of faces already checked for unit stretch."""
    return params._replace(**{name: getattr(params, name)._replace(kappa=None) for name in _PROFILE_NAMES})


def without_unit_kappa(params):
    """Omit zero kappa corrections on plain calls. Transformed calls decide together with the loop operands."""
    if not isinstance(params, CPMLAxisParams) or not is_plain_call():
        return params
    if all(k is None or _unit_profile(k) for k in (getattr(params, name).kappa for name in _PROFILE_NAMES)):
        params = omit_kappa(params)
    return params._replace(magnetic=without_unit_kappa(params.magnetic))


def _get_axis_cell_sizes(grid):
    """Return the six face cell widths, preserving traced mesh entries."""
    return tuple(grid.boundary_cell(axis, side)
                 for axis in "xyz" for side in ("lo", "hi"))


def _of_end_cell(profile, grid, face, width):
    """``profile(dt, width)`` of one face, with the derivative by the end cell that the pads copy.

    Where a declared window leaves that cell out, ``width`` is its declared number. The profile is then formed on the
    host and the step divides by the number, so every execution path holds the same bits. The step multiplies each
    curl over the width by c or by 1/κ - 1 and by nothing else, so the derivative of the division goes with c and κ.
    Outside a compiled call the values are put where the cell is, so a derivative finds its way back to the cell.
    """
    if is_tracer(width) or not hasattr(grid, "cells") or not is_tracer(cells := grid.cells(face[0])):
        return profile(grid.dt, width)

    def declared(dt, cell):
        p = profile(dt, width)
        while hasattr(cell, "batch_dim"):
            cell = cell.val
        return p if is_tracer(cell) or not cell.committed else jax.device_put(p, cell.sharding)

    def at_cell(dt, cell):
        p, ratio = profile(dt, cell), width / cell
        return p._replace(c=p.c * ratio, kappa=1.0 / (1.0 + (1.0 / p.kappa - 1.0) * ratio))

    return si_value_eps_r_grad(declared, at_cell, grid.dt, cells[0 if face.endswith("lo") else -1])


def _pad_profile_at_end(p: CPMLParams, n_active: int, n_alloc: int) -> CPMLParams:
    """Extend a lo-face profile from ``n_active`` to ``n_alloc`` by
    appending no-op entries (σ=0, κ=1, α=0, b=1, c=0) at the end.

    Used when the user requests a lo-face CPML
    thickness below the allocation budget. The padded region (indices
    ``[n_active:n_alloc]``) produces identity updates — no absorption,
    no field modification — so the cells between the active CPML and
    the simulation interior behave like plain Yee cells.
    """
    if n_active >= n_alloc:
        return p
    pad = n_alloc - n_active
    return CPMLParams(
        sigma=jnp.concatenate([p.sigma, jnp.zeros(pad, dtype=p.sigma.dtype)]),
        kappa=jnp.concatenate([p.kappa, jnp.ones(pad, dtype=p.kappa.dtype)]),
        alpha=jnp.concatenate([p.alpha, jnp.zeros(pad, dtype=p.alpha.dtype)]),
        b=jnp.concatenate([p.b, jnp.ones(pad, dtype=p.b.dtype)]),
        c=jnp.concatenate([p.c, jnp.zeros(pad, dtype=p.c.dtype)]),
    )


def _pad_profile_at_start(p: CPMLParams, n_active: int, n_alloc: int) -> CPMLParams:
    """Prepend no-op entries to bring a hi-face (pre-flipped) profile
    up to ``n_alloc``. The active cells stay at the outer boundary end
    of the array (index ``n_alloc - 1``), and the front padding
    corresponds to interior cells that see no absorption.
    """
    if n_active >= n_alloc:
        return p
    pad = n_alloc - n_active
    return CPMLParams(
        sigma=jnp.concatenate([jnp.zeros(pad, dtype=p.sigma.dtype), p.sigma]),
        kappa=jnp.concatenate([jnp.ones(pad, dtype=p.kappa.dtype), p.kappa]),
        alpha=jnp.concatenate([jnp.zeros(pad, dtype=p.alpha.dtype), p.alpha]),
        b=jnp.concatenate([jnp.ones(pad, dtype=p.b.dtype), p.b]),
        c=jnp.concatenate([jnp.zeros(pad, dtype=p.c.dtype), p.c]),
    )


def _flip_profile(p: CPMLParams) -> CPMLParams:
    """Return the hi-face profile for a lo-oriented CPMLParams.

    Pre-computes the flipped (σ, κ, α, b, c) arrays so the scan body
    can access hi-face coefficients via direct field read instead of
    calling ``jnp.flip`` at every step.
    """
    return eager_setup(lambda xp, profile: CPMLParams(*map(xp.flip, profile)), p)


def _cpml_noop_profile(n_layers: int, *, dtype) -> CPMLParams:
    """Return a no-op CPML profile (identity: no absorption).

    Used for faces where PEC boundary is desired instead of CPML.
    With b=1, c=0, kappa=1, the CPML update becomes a no-op and
    the natural PEC boundary condition takes effect.
    """
    return eager_setup(lambda xp: CPMLParams(
        sigma=xp.zeros(n_layers, dtype=dtype),
        kappa=xp.ones(n_layers, dtype=dtype),
        alpha=xp.zeros(n_layers, dtype=dtype),
        b=xp.ones(n_layers, dtype=dtype),
        c=xp.zeros(n_layers, dtype=dtype),
    ))


def _grid_extents(grid) -> tuple[int, int, int]:
    """``(nx, ny, nz)`` for both ``Grid`` and ``NonUniformGrid``."""
    if hasattr(grid, "shape"):
        nx, ny, nz = grid.shape
    else:
        nx, ny, nz = grid.nx, grid.ny, grid.nz
    return int(nx), int(ny), int(nz)


def _axis_buffer_depths(grid, n_alloc: int) -> tuple[int, int, int]:
    """Per-axis CPML scratch-buffer depth: the axis's ACTIVE absorber depth.

    ``min(n_alloc, extent, max(pad_lo, pad_hi))``, floored at 1, on any grid
    that DESCRIBES its per-face absorber; ``min(n_alloc, extent)`` on one
    that does not.

    ``grid.cpml_layers`` is an ALLOCATION BUDGET, not a per-face absorber
    thickness: every face profile is built with its OWN active layer count
    and then no-op-padded up to the budget (``_pad_profile_at_end`` /
    ``_pad_profile_at_start``), and a face with no absorber at all gets the
    all-no-op ``_cpml_noop_profile``. An axis narrower than the budget
    cannot hold that buffer — the face slices ``[:n]`` / ``[-n:]`` silently
    shrink to the axis extent while the length-``n`` profile does not, and
    the scan dies on ``mul got incompatible shapes for broadcasting``. Reachable two ways, both with a per-face
    ``BoundarySpec``:
    an axis whose faces are all PEC/PMC (no padding at all, so its extent is
    just the interior), or an absorbing axis whose per-face
    ``lo_thickness`` / ``hi_thickness`` is well below the budget.

    Clamping is exact rather than a quiet degradation, and that is WHY it is
    a clamp and not a raise. A face's ACTIVE layer count equals the pad the
    grid builder allocated for it (``Grid._face_pad``: ``face_layers[face]``
    on an absorbing face, ``0`` on PEC/PMC/periodic), and every builder sizes
    an axis as ``interior(>= 2) + pad_lo + pad_hi``. So
    ``min(n_alloc, extent) >= max(pad_lo, pad_hi)`` always, and the entries
    this drops — the tail of a lo profile, the head of a pre-flipped hi
    profile — are exactly the no-op padding. Nothing absorbing is removed,
    and the configuration the user asked for is fully realized. Raising
    would instead reject a legitimate cavity-with-one-open-face.

    Precedent for clamping over raising: the non-uniform runner already
    drops non-absorbing axes from the applied set
    (``rfx/nonuniform.py``: ``cpml_axes_eff`` keeps only axes with
    ``pad_lo + pad_hi > 0``), which is why the fixture survives the NU
    lane and dies on the uniform one. ``_assert_absorber_fits`` below covers
    the case this reasoning does NOT license.

    the clamp goes all the way down to the ACTIVE absorber depth
    ``max(pad_lo, pad_hi)`` rather than stopping at the axis extent. Every
    layer between the active depth and the budget is no-op padding
    (``b=1, c=0, kappa=1``), so dropping it cannot change the physics — but
    it does change the EMITTED PROGRAM: with the old clamp, budget 8 and
    budget 9 over the same 4-layer absorber compiled to two different XLA
    fusions, and on arm64 the fusion emitter contracted ``ey + cb*(d1*inv -
    d2*inv)`` one way at depth 8 and the other way at depth 9, so the two
    runs disagreed by 1 ulp on three cells from step 6 onwards. Clamping to
    the active depth makes every budget at or above saturation compile to
    the SAME program, which is what
    ``test_result_saturates_once_the_budget_covers_the_narrowest_axis``
    asserts (buffer shapes AND compiled HLO, not just the field digest).
    What the depth still tracks is the ABSORBER: thinning a face's
    ``lo_thickness`` / ``hi_thickness`` thins the buffer with it, so a
    genuinely different absorber is still a different answer. (A budget
    BELOW a face's allocated pad is not a thinner buffer, it is a request
    that cannot be honoured, and ``_assert_absorber_fits`` rejects it —
    before this change as well as after.)

    The floor of 1 is not physics, it is slicing: the hi-face slices are
    written ``arr[-depth:]``, and ``arr[-0:]`` is the WHOLE axis rather than
    an empty edge, so a face that allocates nothing keeps a single no-op
    layer instead of a zero-length one. Its profile is
    ``_cpml_noop_profile``, so that layer contributes exactly ``psi = 1*0 +
    0*curl = 0``.

    The active-depth clamp is only licensed on a grid that says what each
    FACE allocated, i.e. one carrying ``pad_<axis>_lo`` / ``pad_<axis>_hi``
    (``rfx.grid.Grid`` and ``rfx.nonuniform.NonUniformGrid`` both do). This
    function is also called with duck-typed grids that carry only a whole-
    axis ``pad_<axis>`` and drive ``apply_cpml_e/h`` with the LEGACY
    single-``CPMLParams`` path, where every face gets a real absorbing
    profile of length ``n_alloc`` irrespective of any pad — there, reading
    an absent ``pad_x_lo`` as "no absorber" would thin a real 10-layer
    absorber to one layer (measured on
    ``tests/unit/sparams/test_overlap_extraction.py``: overlap-vs-V/I S21
    went from < 1e-4 to 1.3e-2). So an axis whose per-face pads are not
    stated keeps the ``min(n_alloc, extent)`` clamp: nothing is
    known to be no-op there, so nothing is dropped.

    The same reasoning applies to an axis the GRID excludes from
    ``cpml_axes``, and that half was missing when this landed. ``Grid``
    gives such an axis ``pad_lo = pad_hi = 0`` (``Grid._face_pad`` returns
    0 for ``axis not in self.cpml_axes``), but ``init_cpml`` does not read
    ``cpml_axes`` at all: unless the face is PEC/PMC it still builds a
    REAL absorbing profile of length ``n_alloc`` there, and
    ``rfx.simulation.run`` historically applied it whenever its own
    ``cpml_axes`` argument (then defaulting to ``"xyz"``) named the axis.
    So "pads of 0" on such an axis means "the grid allocates no padding
    cells", not "there is no absorber", and clamping on it thinned a real
    8-layer absorber to 1. Measured on
    ``rfx.run(Grid(freq_max=10e9, domain=(0.02,)*3, cpml_axes="z"), …)``
    for 200 steps: field digest ``d5ffa08245a4cb82`` before this guard's
    second clause and ``4da793698805a454`` with the one-sided guard, with
    residual E energy dropping 1.6401e+01 -> 8.3653e+00 (-49%). Both
    clauses are therefore the same rule: clamp only where the grid
    positively states that the face allocated nothing AND that the axis is
    one this grid absorbs on. The runner defaults its axes to the
    grid and refuses explicit additions, so these unpadded-axis profiles
    are unused by the runner. The buffer-depth rule remains intact.
    """
    extents = _grid_extents(grid)
    depths = []
    for axis_idx, axis in enumerate("xyz"):
        pad_lo = getattr(grid, f"pad_{axis}_lo", None)
        pad_hi = getattr(grid, f"pad_{axis}_hi", None)
        if (pad_lo is None and pad_hi is None) or \
                axis not in getattr(grid, "cpml_axes", "xyz"):
            depths.append(min(int(n_alloc), extents[axis_idx]))
            continue
        active = max(int(pad_lo or 0), int(pad_hi or 0))
        depths.append(max(1, min(int(n_alloc), extents[axis_idx], active)))
    return depths[0], depths[1], depths[2]


def _assert_absorber_fits(grid, depths: tuple[int, int, int]) -> None:
    """Reject a grid whose ALLOCATED absorber is wider than its own axis.

    The clamp in :func:`_axis_buffer_depths` is only exact while every
    face's allocated pad fits inside its axis. That invariant holds for
    ``rfx.grid.Grid`` and ``rfx.nonuniform.NonUniformGrid`` by construction
    (an axis is ``interior + pad_lo + pad_hi``), so this cannot fire from
    any public constructor today — it exists so a future grid builder
    cannot reintroduce a SILENTLY thinned absorber through the clamp. A
    request that genuinely cannot be honoured is an error, not something to
    round down.
    """
    for axis_idx, axis in enumerate("xyz"):
        depth = depths[axis_idx]
        for side in ("lo", "hi"):
            pad = int(getattr(grid, f"pad_{axis}_{side}", 0) or 0)
            if pad > depth:
                raise ValueError(
                    f"CPML face {axis}_{side} allocates {pad} absorbing "
                    f"layers but the {axis} axis is only {depth} cell(s) "
                    f"wide, so the absorber cannot be applied at its "
                    f"requested thickness. Reduce cpml_layers (or that "
                    f"face's lo_thickness/hi_thickness) or enlarge the "
                    f"domain on {axis}."
                )


def init_cpml(grid, *, kappa_max: float | None = None,
              pec_faces: set[str] | None = None,
              pmc_faces: set[str] | None = None,
              field_dtype=jnp.float32, state_allocator=None) -> tuple[CPMLAxisParams, CPMLState]:
    """Initialize CPML parameters and zero-valued auxiliary fields.

    Creates per-axis CPML profiles so that each face uses the correct
    cell size for its sigma_max and curl scaling.  On uniform grids
    (dx=dy=dz) all profiles are identical (backward compatible).

    Parameters
    ----------
    grid : Grid or NonUniformGrid (duck-typed)
        Simulation grid. Reads ``boundary_cell(axis, side)`` for each face.
    kappa_max : float or None
        Maximum κ stretching parameter for CFS-CPML.
    pec_faces : set of str or None
        Faces to force PEC (no absorption).  Valid names:
        ``"x_lo"``, ``"x_hi"``, ``"y_lo"``, ``"y_hi"``,
        ``"z_lo"``, ``"z_hi"``.  Default: None (CPML on all faces).
    pmc_faces : set of str or None
        Faces carrying a PMC reflector (per-face padding puts
        ``pad=0`` cells on that side of the axis). Like ``pec_faces``
        these faces receive a no-op CPML profile — otherwise the
        ``apply_cpml_e/h`` slices ``[:, :n, :]`` etc. would apply
        absorber coefficients to the first ``n`` *interior* cells on
        the PMC side and dissipate energy that should reflect.
    """
    if kappa_max is None:
        kappa_max = _declared_stretch(grid)
    if pec_faces is None:
        pec_faces = getattr(grid, "pec_faces", None) or set()
    if pmc_faces is None:
        pmc_faces = getattr(grid, "pmc_faces", None) or set()
    noop_faces = set(pec_faces) | set(pmc_faces)
    n = grid.cpml_layers
    dx_x_lo, dx_x_hi, dx_y_lo, dx_y_hi, dz_lo, dz_hi = _get_axis_cell_sizes(grid)

    dtype = jnp.promote_types(jnp.finfo(field_dtype).dtype, jnp.float32)
    alpha_max = band_peak_shift(getattr(grid, "freq_max", None), dtype)
    noop = _cpml_noop_profile(n, dtype=dtype)
    from rfx.boundaries.depths import grid_face_depths

    face_layers = getattr(grid, "face_layers", None) or {}
    grid_axes = getattr(grid, "cpml_axes", "xyz")
    depths = {record.name: record.realized for record in grid_face_depths(
        grid, budget=n, pec_faces=pec_faces, pmc_faces=pmc_faces,
    )}
    for face_name in depths:
        if face_name[0] not in grid_axes and face_name not in noop_faces:
            depths[face_name] = int(face_layers.get(face_name, n))

    def _face_profile(n_active, cell_size, face_name, sample_offset):
        return _of_end_cell(
            lambda dt, width: _cpml_profile(n_active, dt, width, kappa_max=kappa_max, sample_offset=sample_offset,
                                            dtype=dtype, alpha_max=alpha_max), grid, face_name, cell_size)

    def _lo_face_profile(is_noop: bool, cell_size, face_name: str,
                         sample_offset: float = 0.0) -> CPMLParams:
        n_active = depths[face_name]
        if is_noop or n_active == 0:
            return noop
        p = _face_profile(n_active, cell_size, face_name, sample_offset)
        return _pad_profile_at_end(p, n_active, n)

    def _hi_face_profile(is_noop: bool, cell_size, face_name: str,
                         sample_offset: float = 0.0) -> CPMLParams:
        n_active = depths[face_name]
        if is_noop or n_active == 0:
            return noop
        base = _face_profile(n_active, cell_size, face_name, sample_offset)
        return _pad_profile_at_start(_flip_profile(base), n_active, n)

    prof_x_lo = _lo_face_profile("x_lo" in noop_faces, dx_x_lo, "x_lo")
    prof_x_hi = _hi_face_profile("x_hi" in noop_faces, dx_x_hi, "x_hi")
    prof_y_lo = _lo_face_profile("y_lo" in noop_faces, dx_y_lo, "y_lo")
    prof_y_hi = _hi_face_profile("y_hi" in noop_faces, dx_y_hi, "y_hi")
    prof_z_lo = _lo_face_profile("z_lo" in noop_faces, dz_lo, "z_lo")
    prof_z_hi = _hi_face_profile("z_hi" in noop_faces, dz_hi, "z_hi")

    params = CPMLAxisParams(
        x_lo=prof_x_lo, x_hi=prof_x_hi,
        y_lo=prof_y_lo, y_hi=prof_y_hi,
        z_lo=prof_z_lo, z_hi=prof_z_hi,
        dx_x_lo=dx_x_lo, dx_x_hi=dx_x_hi,
        dx_y_lo=dx_y_lo, dx_y_hi=dx_y_hi,
        dz_lo=dz_lo, dz_hi=dz_hi,
        magnetic=CPMLAxisParams(
            x_lo=_lo_face_profile("x_lo" in noop_faces, dx_x_lo, "x_lo", .5),
            x_hi=_hi_face_profile("x_hi" in noop_faces, dx_x_hi, "x_hi", -.5),
            y_lo=_lo_face_profile("y_lo" in noop_faces, dx_y_lo, "y_lo", .5),
            y_hi=_hi_face_profile("y_hi" in noop_faces, dx_y_hi, "y_hi", -.5),
            z_lo=_lo_face_profile("z_lo" in noop_faces, dz_lo, "z_lo", .5),
            z_hi=_hi_face_profile("z_hi" in noop_faces, dz_hi, "z_hi", -.5),
            dx_x_lo=dx_x_lo, dx_x_hi=dx_x_hi, dx_y_lo=dx_y_lo, dx_y_hi=dx_y_hi,
            dz_lo=dz_lo, dz_hi=dz_hi,
        ),
    )

    nx, ny, nz = _grid_extents(grid)
    n_x, n_y, n_z = _axis_buffer_depths(grid, n)
    _assert_absorber_fits(grid, (n_x, n_y, n_z))

    psi_dtype = jnp.promote_types(field_dtype, jnp.float32)

    extents = (nx, ny, nz)
    depths = (n_x, n_y, n_z)
    buffers = {}
    for name in CPMLState._fields:
        axis = "xyz".index(name.split("_")[-1][0])
        shape = tuple(depths[i] if i == axis else extents[i] for i in range(3))
        buffers[name] = (setup_zeros(shape, psi_dtype) if state_allocator is None
                         else state_allocator(name, shape, psi_dtype))
    state = CPMLState(**buffers)

    return params, state


def _clip_lo(arr, depth: int, n_alloc: int):
    """Front ``depth`` entries of a lo-face profile.

    Returns the array UNCHANGED on the common ``depth == n_alloc`` path so
    the emitted graph — and therefore every currently-working field byte —
    is untouched. When the axis is narrower than the allocation budget the
    dropped tail is no-op padding (see :func:`_axis_buffer_depths`).
    """
    return arr if depth >= n_alloc else arr[:depth]


def _clip_hi(arr, depth: int, n_alloc: int):
    """Trailing ``depth`` entries of a PRE-FLIPPED hi-face profile.

    Hi profiles are stored outermost-cell-last, so the active layers live at
    the END and the head is the no-op padding — the mirror of
    :func:`_clip_lo`.
    """
    return arr if depth >= n_alloc else arr[n_alloc - depth:]


def _kappa_correction(kappa, curl_slice, shape_broadcast):
    """Compute the κ correction term: (1/κ - 1) * curl.

    When κ=1, this returns 0 (no correction). When κ>1, this reduces
    the curl contribution inside the PML region by dividing by κ.

    Parameters
    ----------
    kappa : array (n_layers,)
        κ profile values.
    curl_slice : array
        The curl component slice in the PML region.
    shape_broadcast : str
        How to reshape kappa for broadcasting. One of 'x', 'y', 'z'.
    """
    k = kappa[:, None, None]
    return (1.0 / k - 1.0) * curl_slice


def _ce_si(eps_r, dt):
    """The psi coefficient ``dt/eps`` of the E correction, SI spelling."""
    return dt / (eps_r * EPS_0)


def _ce_eps_r(eps_r, dt):
    return (dt / EPS_0) / eps_r


def _ce_from_inv_si(inv, dt):
    """``dt/eps`` from ``inv = 1/eps_r``, SI spelling."""
    return dt * inv / EPS_0


def _ce_from_inv_eps_r(inv, dt):
    return (dt / EPS_0) * inv


def _edge_materials(materials, grid, boundary):
    """The permittivity and conductivity per E component that ``update_e`` steps these materials with."""
    from rfx.core.yee import component_e_materials
    from rfx.geometry.rasterize_grid import unpadded_high_walls
    from rfx.model.materials import electric_cell_sizes
    if materials.sigma is None:
        materials = materials._replace(sigma=jnp.zeros_like(materials.eps_r))
    if materials.components is not None:
        return materials.components.eps_update, materials.components.sigma_update
    periodic = (boundary.periodic if boundary is not None
                else tuple(a in getattr(grid, "periodic_axes", "") for a in "xyz"))
    return component_e_materials(materials, periodic, high_wall=unpadded_high_walls(grid),
                                 cell_sizes=electric_cell_sizes(grid))


def _curl_operand(field):
    """Accumulate both neighbour contributions before rounding back to storage."""
    return field.astype(jnp.promote_types(field.dtype, jnp.float32))


class FaceCurl(NamedTuple):
    """Tangential inverse permittivity, permittivity and conductivity by face."""

    ex: dict
    ey: dict
    ez: dict


def _inverse_curl(inv, materials, dt):
    inv = jnp.asarray(inv)
    dtype = getattr(getattr(materials, "eps_r", None), "dtype", None)
    if dtype is not None:
        inv = inv.astype(dtype)
    return si_value_eps_r_grad(_ce_from_inv_si, _ce_from_inv_eps_r, inv, dt)


def face_curl(grid, field, inverse, loss, boundary, frame=None):
    """Window Lorentz operands before scan, retaining the slab arithmetic in the step."""
    depths = _axis_buffer_depths(grid, grid.cpml_layers)
    periodic = boundary.periodic if boundary is not None else (False,) * 3
    _, windows, _, _ = face_windows(field.shape, depths, frame, periodic, grid)
    eps, sigma, use_inverse = loss
    if use_inverse:
        raise ValueError("Lorentz CPML requires the electric edge permittivity")
    return FaceCurl(*(
        {name: (inv[w], e[w], s[w]) for name, w in windows.items() if name[0] != axis}
        for axis, inv, e, s in zip("xyz", inverse, eps, sigma)))


def apply_cpml_e(
    state, cpml_params, cpml_state: CPMLState, grid,
    axes: str = "xyz", materials=None,
    inv_eps_r_update=None,
    boundary=None, *, faces=ALL_FACES, e_loss=None, e_curl_coeff=None,
    frame=None, owned=None,
) -> tuple:
    """Apply slab-local CPML correction to the selected E-field faces.

    ``faces`` is a static iterable of ``x_lo``, ``x_hi``, ``y_lo``, ``y_hi``,
    ``z_lo``, ``z_hi`` (default: all six), intersected with ``axes``. Excluded
    faces leave both the field and their psi state untouched. Psi uses field
    (x, y, z) axis order. Selection is never inferred from array endpoints.

    ``frame`` maps axis letters to static ``(lo, hi)`` bounds; omitted axes
    use the full array extent. A framed axis uses each face's realized depth and preserves its psi's
    identity padding. ``owned`` maps face names to boolean scalars, which
    select the updated psi and field slabs; absent names are unconditional.

    Accepts either legacy ``CPMLParams`` (single profile, backward
    compatible) or ``CPMLAxisParams`` (per-axis profiles for
    anisotropic grids).

    Parameters
    ----------
    inv_eps_r_update : (inv_ex, inv_ey, inv_ez) or None
        Per-component INVERSE relative permittivity that the E half-step
        itself used, when that is not ``materials.eps_r`` — i.e. the
        subpixel-smoothing paths: ``1/aniso_eps`` for Stage 1
        (``update_e_aniso``) and ``aniso_inv_eps`` as-is for Stage 2
        (``update_e_aniso_inv``, where ``inv = 0`` is a frozen PEC cell and
        correctly receives no psi correction). ``None`` forms the edge
        values of ``materials`` as ``update_e`` does.

        **Why this exists.** The E update in a CPML cell is assembled
        from two halves, and until this parameter they could take their
        permittivity from two different arrays::

            E^{n+1} = E^n + (dt/(eps_a*EPS_0)) * curl      <- update_e_aniso
                          + (dt/(eps_b*EPS_0)) * psi       <- here

        ``kappa_max`` defaults to 1.0, so the kappa term below is exactly zero
        and ``ce * psi`` is the whole correction. With
        ``psi = b*psi_prev + c*curl`` and ``c in (-1, 0]``, the instantaneous
        curl coefficient is proportional to ``1/eps_a + c/eps_b``, which is
        non-negative for every ``c`` when ``eps_a == eps_b`` and goes NEGATIVE
        once ``|c| * eps_a / eps_b > 1``. A one-cell amplification analysis
        puts the spectral radius at exactly 1.0 for ``eps_b >= eps_a`` and
        above 1 for every ``eps_b < eps_a`` (2.21 at the measured failing
        cell, eps_a = 6.5 against eps_b = 1.0). Omitting ``materials=``
        reaches the same inequality from the other side: ``eps_b = 1``
        inside an ``eps_a = eps_r`` dielectric, producing exponential
        divergence and all-NaN s11.

        A subpixel-smoothed interface cell inside a CPML pad has
        ``eps_a != eps_b`` by construction: the smoothed array carries the
        Kottke interface value while the staircase ``materials.eps_r`` at the
        same cell reads whichever side the sample point fell on.

    The psi and kappa corrections use the E update's curl coefficient:
    its per-component loss divides the historical coefficient, or the
    Debye/mixed owner's ``e_curl_coeff`` overrides it.

    e_loss : tuple of three arrays or None
        The E update's per-component loss. Defaults to the loss of the material on each edge.
    e_curl_coeff : tuple of three arrays, FaceCurl or None
        The E update's dispersive curl coefficient or its tangential face operands.
    """
    faces = selected_faces(axes, faces)
    n = grid.cpml_layers
    n_x, n_y, n_z = _axis_buffer_depths(grid, n)
    frame, windows, psi_windows, face_depths = face_windows(state.ex.shape, (n_x, n_y, n_z), frame,
                                  boundary.periodic if boundary is not None else (False,) * 3, grid)
    faces = faces.intersection(face for face, depth in face_depths.items() if depth)
    owned = {} if owned is None else owned
    from rfx.boundaries.electric_coefficient import coefficient_dt
    dt = coefficient_dt(grid.dt, state.ex.dtype)
    if inv_eps_r_update is not None:
        _ce_ex, _ce_ey, _ce_ez = (_inverse_curl(v, materials, dt) for v in inv_eps_r_update)
    elif isinstance(e_curl_coeff, FaceCurl):
        _ce_ex, _ce_ey, _ce_ez = e_curl_coeff
    elif materials is not None:
        eps_edge, sigma_edge = _edge_materials(materials, grid, boundary)
        _ce_ex, _ce_ey, _ce_ez = (si_value_eps_r_grad(_ce_si, _ce_eps_r, eps, dt) for eps in eps_edge)
    else:
        _ce_ex = _ce_ey = _ce_ez = None

    from rfx.boundaries.electric_coefficient import corrected_coefficient
    from rfx.core.yee import e_coeffs_eps_r_units
    if e_loss is None and e_curl_coeff is None and materials is not None:
        if materials.sigma is not None:
            inverse = inv_eps_r_update is not None
            if inverse:
                _, sigma_edge = _edge_materials(materials, grid, boundary)
            e_loss = tuple(e_coeffs_eps_r_units(eps, sigma, dt, inverse=inverse)[0]
                           for eps, sigma in zip(inv_eps_r_update if inverse else eps_edge, sigma_edge))

    def _face(arr, axis: int, lo: bool):
        """Slice a per-component coefficient to one PML face region."""
        if arr is None:
            return dt / EPS_0
        face = f"{'xyz'[axis]}_{'lo' if lo else 'hi'}"
        if isinstance(e_curl_coeff, FaceCurl):
            inv, eps, sigma = arr[face]
            loss, _ = e_coeffs_eps_r_units(eps, sigma, dt)
            return corrected_coefficient(_inverse_curl(inv, materials, dt), loss)
        return arr[windows[face]]

    if not isinstance(e_curl_coeff, FaceCurl) and (e_loss is not None or e_curl_coeff is not None):
        _ce_ex, _ce_ey, _ce_ez = tuple(
            corrected_coefficient(
                _face(None, 0, True) if ce is None else ce,
                None if e_loss is None else e_loss[c],
                None if e_curl_coeff is None else e_curl_coeff[c])
            for c, ce in enumerate((_ce_ex, _ce_ey, _ce_ez)))

    ce_ey_xlo = _face(_ce_ey, 0, True)
    ce_ey_xhi = _face(_ce_ey, 0, False)
    ce_ez_xlo = _face(_ce_ez, 0, True)
    ce_ez_xhi = _face(_ce_ez, 0, False)
    ce_ex_ylo = _face(_ce_ex, 1, True)
    ce_ex_yhi = _face(_ce_ex, 1, False)
    ce_ez_ylo = _face(_ce_ez, 1, True)
    ce_ez_yhi = _face(_ce_ez, 1, False)
    ce_ex_zlo = _face(_ce_ex, 2, True)
    ce_ex_zhi = _face(_ce_ex, 2, False)
    ce_ey_zlo = _face(_ce_ey, 2, True)
    ce_ey_zhi = _face(_ce_ey, 2, False)

    if isinstance(cpml_params, CPMLAxisParams):
        px_lo, px_hi = cpml_params.x_lo, cpml_params.x_hi
        py_lo, py_hi = cpml_params.y_lo, cpml_params.y_hi
        pz_lo, pz_hi = cpml_params.z_lo, cpml_params.z_hi
        dx_x_lo, dx_x_hi = cpml_params.dx_x_lo, cpml_params.dx_x_hi
        dx_y_lo, dx_y_hi = cpml_params.dx_y_lo, cpml_params.dx_y_hi
        dz_lo, dz_hi = cpml_params.dz_lo, cpml_params.dz_hi
    else:
        px_lo = py_lo = pz_lo = cpml_params
        px_hi = py_hi = pz_hi = _flip_profile(cpml_params)
        (dx_x_lo, dx_x_hi, dx_y_lo, dx_y_hi, dz_lo, dz_hi) = _get_axis_cell_sizes(grid)

    b_x_lo = _clip_lo(px_lo.b, face_depths["x_lo"], n)[:, None, None]
    c_x_lo = _clip_lo(px_lo.c, face_depths["x_lo"], n)[:, None, None]
    b_x_hi = _clip_hi(px_hi.b, face_depths["x_hi"], n)[:, None, None]
    c_x_hi = _clip_hi(px_hi.c, face_depths["x_hi"], n)[:, None, None]
    b_y_lo = _clip_lo(py_lo.b, face_depths["y_lo"], n)[None, :, None]
    c_y_lo = _clip_lo(py_lo.c, face_depths["y_lo"], n)[None, :, None]
    b_y_hi = _clip_hi(py_hi.b, face_depths["y_hi"], n)[None, :, None]
    c_y_hi = _clip_hi(py_hi.c, face_depths["y_hi"], n)[None, :, None]
    b_zl = _clip_lo(pz_lo.b, face_depths["z_lo"], n)[None, None, :]
    c_zl = _clip_lo(pz_lo.c, face_depths["z_lo"], n)[None, None, :]
    b_zh = _clip_hi(pz_hi.b, face_depths["z_hi"], n)[None, None, :]
    c_zh = _clip_hi(pz_hi.c, face_depths["z_hi"], n)[None, None, :]
    stretched = _stretches(px_lo, px_hi, py_lo, py_hi, pz_lo, pz_hi)
    if stretched:
        k_x_lo = _clip_lo(px_lo.kappa, face_depths["x_lo"], n)[:, None, None]
        k_x_hi = _clip_hi(px_hi.kappa, face_depths["x_hi"], n)[:, None, None]
        k_y_lo = _clip_lo(py_lo.kappa, face_depths["y_lo"], n)[None, :, None]
        k_y_hi = _clip_hi(py_hi.kappa, face_depths["y_hi"], n)[None, :, None]
        k_zl = _clip_lo(pz_lo.kappa, face_depths["z_lo"], n)[None, None, :]
        k_zh = _clip_hi(pz_hi.kappa, face_depths["z_hi"], n)[None, None, :]

    _fdtype = state.ex.dtype
    _work = jnp.promote_types(_fdtype, jnp.float32)
    stored = state
    state = state._replace(
        hx=_curl_operand(state.hx),
        hy=_curl_operand(state.hy),
        hz=_curl_operand(state.hz),
    )
    ex = state.ex.astype(_work)
    terms_ex = []
    ey = state.ey.astype(_work)
    terms_ey = []
    ez = state.ez.astype(_work)
    terms_ez = []


    if "x_lo" in faces:
        hz_xlo = state.hz[windows["x_lo"]]
        hz_shifted_xlo = slab_neighbor(state.hz, 0, face_depths["x_lo"], True, False, boundary=boundary, h_neighbor=h_neighbor, frame=frame[0])
        curl_hz_dx_xlo = (hz_xlo - hz_shifted_xlo) / dx_x_lo

        new_psi_ey_xlo = b_x_lo * cpml_state.psi_ey_xlo[psi_windows["x_lo"]] + c_x_lo * curl_hz_dx_xlo
        new_psi_ey_xlo = owned_psi(new_psi_ey_xlo, cpml_state.psi_ey_xlo[psi_windows["x_lo"]], owned.get("x_lo"))
        terms_ey.append((windows["x_lo"], -ce_ey_xlo * new_psi_ey_xlo, owned.get("x_lo")))
        if stretched:
            terms_ey.append((windows["x_lo"], -ce_ey_xlo * (1.0 / k_x_lo - 1.0) * curl_hz_dx_xlo, owned.get("x_lo")))
    else:
        new_psi_ey_xlo = cpml_state.psi_ey_xlo

    if "x_hi" in faces:
        hz_xhi = state.hz[windows["x_hi"]]
        hz_shifted_xhi = slab_neighbor(state.hz, 0, face_depths["x_hi"], False, False, boundary=boundary, h_neighbor=h_neighbor, frame=frame[0])
        curl_hz_dx_xhi = (hz_xhi - hz_shifted_xhi) / dx_x_hi

        new_psi_ey_xhi = b_x_hi * cpml_state.psi_ey_xhi[psi_windows["x_hi"]] + c_x_hi * curl_hz_dx_xhi
        new_psi_ey_xhi = owned_psi(new_psi_ey_xhi, cpml_state.psi_ey_xhi[psi_windows["x_hi"]], owned.get("x_hi"))
        terms_ey.append((windows["x_hi"], -ce_ey_xhi * new_psi_ey_xhi, owned.get("x_hi")))
        if stretched:
            terms_ey.append((windows["x_hi"], -ce_ey_xhi * (1.0 / k_x_hi - 1.0) * curl_hz_dx_xhi, owned.get("x_hi")))
    else:
        new_psi_ey_xhi = cpml_state.psi_ey_xhi

    if "x_lo" in faces:
        hy_xlo = state.hy[windows["x_lo"]]
        hy_shifted_xlo = slab_neighbor(state.hy, 0, face_depths["x_lo"], True, False, boundary=boundary, h_neighbor=h_neighbor, frame=frame[0])
        curl_hy_dx_xlo = (hy_xlo - hy_shifted_xlo) / dx_x_lo

        new_psi_ez_xlo = b_x_lo * cpml_state.psi_ez_xlo[psi_windows["x_lo"]] + c_x_lo * curl_hy_dx_xlo
        new_psi_ez_xlo = owned_psi(new_psi_ez_xlo, cpml_state.psi_ez_xlo[psi_windows["x_lo"]], owned.get("x_lo"))
        terms_ez.append((windows["x_lo"], ce_ez_xlo * new_psi_ez_xlo, owned.get("x_lo")))
        if stretched:
            terms_ez.append((windows["x_lo"], ce_ez_xlo * (1.0 / k_x_lo - 1.0) * curl_hy_dx_xlo, owned.get("x_lo")))
    else:
        new_psi_ez_xlo = cpml_state.psi_ez_xlo

    if "x_hi" in faces:
        hy_xhi = state.hy[windows["x_hi"]]
        hy_shifted_xhi = slab_neighbor(state.hy, 0, face_depths["x_hi"], False, False, boundary=boundary, h_neighbor=h_neighbor, frame=frame[0])
        curl_hy_dx_xhi = (hy_xhi - hy_shifted_xhi) / dx_x_hi

        new_psi_ez_xhi = b_x_hi * cpml_state.psi_ez_xhi[psi_windows["x_hi"]] + c_x_hi * curl_hy_dx_xhi
        new_psi_ez_xhi = owned_psi(new_psi_ez_xhi, cpml_state.psi_ez_xhi[psi_windows["x_hi"]], owned.get("x_hi"))
        terms_ez.append((windows["x_hi"], ce_ez_xhi * new_psi_ez_xhi, owned.get("x_hi")))
        if stretched:
            terms_ez.append((windows["x_hi"], ce_ez_xhi * (1.0 / k_x_hi - 1.0) * curl_hy_dx_xhi, owned.get("x_hi")))
    else:
        new_psi_ez_xhi = cpml_state.psi_ez_xhi


    if "y_lo" in faces:
        hz_ylo = state.hz[windows["y_lo"]]
        hz_shifted_ylo = slab_neighbor(state.hz, 1, face_depths["y_lo"], True, False, boundary=boundary, h_neighbor=h_neighbor, frame=frame[1])
        curl_hz_dy_ylo = (hz_ylo - hz_shifted_ylo) / dx_y_lo


        new_psi_ex_ylo = b_y_lo * cpml_state.psi_ex_ylo[psi_windows["y_lo"]] + c_y_lo * curl_hz_dy_ylo
        terms_ex.append((windows["y_lo"], ce_ex_ylo * new_psi_ex_ylo, owned.get("y_lo")))
        if stretched:
            kappa_corr_ylo = (1.0 / k_y_lo - 1.0) * curl_hz_dy_ylo
            terms_ex.append((windows["y_lo"], ce_ex_ylo * kappa_corr_ylo, owned.get("y_lo")))
    else:
        new_psi_ex_ylo = cpml_state.psi_ex_ylo

    if "y_hi" in faces:
        hz_yhi = state.hz[windows["y_hi"]]
        hz_shifted_yhi = slab_neighbor(state.hz, 1, face_depths["y_hi"], False, False, boundary=boundary, h_neighbor=h_neighbor, frame=frame[1])
        curl_hz_dy_yhi = (hz_yhi - hz_shifted_yhi) / dx_y_hi


        new_psi_ex_yhi = b_y_hi * cpml_state.psi_ex_yhi[psi_windows["y_hi"]] + c_y_hi * curl_hz_dy_yhi
        terms_ex.append((windows["y_hi"], ce_ex_yhi * new_psi_ex_yhi, owned.get("y_hi")))
        if stretched:
            kappa_corr_yhi = (1.0 / k_y_hi - 1.0) * curl_hz_dy_yhi
            terms_ex.append((windows["y_hi"], ce_ex_yhi * kappa_corr_yhi, owned.get("y_hi")))
    else:
        new_psi_ex_yhi = cpml_state.psi_ex_yhi

    if "y_lo" in faces:
        hx_ylo = state.hx[windows["y_lo"]]
        hx_shifted_ylo = slab_neighbor(state.hx, 1, face_depths["y_lo"], True, False, boundary=boundary, h_neighbor=h_neighbor, frame=frame[1])
        curl_hx_dy_ylo = (hx_ylo - hx_shifted_ylo) / dx_y_lo


        new_psi_ez_ylo = b_y_lo * cpml_state.psi_ez_ylo[psi_windows["y_lo"]] + c_y_lo * curl_hx_dy_ylo
        terms_ez.append((windows["y_lo"], -ce_ez_ylo * new_psi_ez_ylo, owned.get("y_lo")))
        if stretched:
            kappa_corr_ez_ylo = (1.0 / k_y_lo - 1.0) * curl_hx_dy_ylo
            terms_ez.append((windows["y_lo"], -ce_ez_ylo * kappa_corr_ez_ylo, owned.get("y_lo")))
    else:
        new_psi_ez_ylo = cpml_state.psi_ez_ylo

    if "y_hi" in faces:
        hx_yhi = state.hx[windows["y_hi"]]
        hx_shifted_yhi = slab_neighbor(state.hx, 1, face_depths["y_hi"], False, False, boundary=boundary, h_neighbor=h_neighbor, frame=frame[1])
        curl_hx_dy_yhi = (hx_yhi - hx_shifted_yhi) / dx_y_hi


        new_psi_ez_yhi = b_y_hi * cpml_state.psi_ez_yhi[psi_windows["y_hi"]] + c_y_hi * curl_hx_dy_yhi
        terms_ez.append((windows["y_hi"], -ce_ez_yhi * new_psi_ez_yhi, owned.get("y_hi")))
        if stretched:
            kappa_corr_ez_yhi = (1.0 / k_y_hi - 1.0) * curl_hx_dy_yhi
            terms_ez.append((windows["y_hi"], -ce_ez_yhi * kappa_corr_ez_yhi, owned.get("y_hi")))
    else:
        new_psi_ez_yhi = cpml_state.psi_ez_yhi


    if "z_lo" in faces:
        hy_zlo = state.hy[windows["z_lo"]]
        hy_shifted_zlo = slab_neighbor(state.hy, 2, face_depths["z_lo"], True, False, boundary=boundary, h_neighbor=h_neighbor, frame=frame[2])
        curl_hy_dz_zlo = (hy_zlo - hy_shifted_zlo) / dz_lo


        new_psi_ex_zlo = b_zl * cpml_state.psi_ex_zlo[psi_windows["z_lo"]] + c_zl * curl_hy_dz_zlo
        terms_ex.append((windows["z_lo"], -ce_ex_zlo * new_psi_ex_zlo, owned.get("z_lo")))
        if stretched:
            kappa_corr_ex_zlo = (1.0 / k_zl - 1.0) * curl_hy_dz_zlo
            terms_ex.append((windows["z_lo"], -ce_ex_zlo * kappa_corr_ex_zlo, owned.get("z_lo")))
    else:
        new_psi_ex_zlo = cpml_state.psi_ex_zlo

    if "z_hi" in faces:
        hy_zhi = state.hy[windows["z_hi"]]
        hy_shifted_zhi = slab_neighbor(state.hy, 2, face_depths["z_hi"], False, False, boundary=boundary, h_neighbor=h_neighbor, frame=frame[2])
        curl_hy_dz_zhi = (hy_zhi - hy_shifted_zhi) / dz_hi


        new_psi_ex_zhi = b_zh * cpml_state.psi_ex_zhi[psi_windows["z_hi"]] + c_zh * curl_hy_dz_zhi
        terms_ex.append((windows["z_hi"], -ce_ex_zhi * new_psi_ex_zhi, owned.get("z_hi")))
        if stretched:
            kappa_corr_ex_zhi = (1.0 / k_zh - 1.0) * curl_hy_dz_zhi
            terms_ex.append((windows["z_hi"], -ce_ex_zhi * kappa_corr_ex_zhi, owned.get("z_hi")))
    else:
        new_psi_ex_zhi = cpml_state.psi_ex_zhi

    if "z_lo" in faces:
        hx_zlo = state.hx[windows["z_lo"]]
        hx_shifted_zlo = slab_neighbor(state.hx, 2, face_depths["z_lo"], True, False, boundary=boundary, h_neighbor=h_neighbor, frame=frame[2])
        curl_hx_dz_zlo = (hx_zlo - hx_shifted_zlo) / dz_lo


        new_psi_ey_zlo = b_zl * cpml_state.psi_ey_zlo[psi_windows["z_lo"]] + c_zl * curl_hx_dz_zlo
        terms_ey.append((windows["z_lo"], ce_ey_zlo * new_psi_ey_zlo, owned.get("z_lo")))
        if stretched:
            kappa_corr_ey_zlo = (1.0 / k_zl - 1.0) * curl_hx_dz_zlo
            terms_ey.append((windows["z_lo"], ce_ey_zlo * kappa_corr_ey_zlo, owned.get("z_lo")))
    else:
        new_psi_ey_zlo = cpml_state.psi_ey_zlo

    if "z_hi" in faces:
        hx_zhi = state.hx[windows["z_hi"]]
        hx_shifted_zhi = slab_neighbor(state.hx, 2, face_depths["z_hi"], False, False, boundary=boundary, h_neighbor=h_neighbor, frame=frame[2])
        curl_hx_dz_zhi = (hx_zhi - hx_shifted_zhi) / dz_hi


        new_psi_ey_zhi = b_zh * cpml_state.psi_ey_zhi[psi_windows["z_hi"]] + c_zh * curl_hx_dz_zhi
        terms_ey.append((windows["z_hi"], ce_ey_zhi * new_psi_ey_zhi, owned.get("z_hi")))
        if stretched:
            kappa_corr_ey_zhi = (1.0 / k_zh - 1.0) * curl_hx_dz_zhi
            terms_ey.append((windows["z_hi"], ce_ey_zhi * kappa_corr_ey_zhi, owned.get("z_hi")))
    else:
        new_psi_ey_zhi = cpml_state.psi_ey_zhi


    state = stored._replace(
        ex=apply_ordered(ex, terms_ex).astype(_fdtype),
        ey=apply_ordered(ey, terms_ey).astype(_fdtype),
        ez=apply_ordered(ez, terms_ez).astype(_fdtype),
    )
    cpml_state = cpml_state._replace(
        psi_ey_xlo=store_psi(cpml_state.psi_ey_xlo, new_psi_ey_xlo,
            psi_windows["x_lo"], None) if "x_lo" in faces else cpml_state.psi_ey_xlo,
        psi_ey_xhi=store_psi(cpml_state.psi_ey_xhi, new_psi_ey_xhi,
            psi_windows["x_hi"], None) if "x_hi" in faces else cpml_state.psi_ey_xhi,
        psi_ez_xlo=store_psi(cpml_state.psi_ez_xlo, new_psi_ez_xlo,
            psi_windows["x_lo"], None) if "x_lo" in faces else cpml_state.psi_ez_xlo,
        psi_ez_xhi=store_psi(cpml_state.psi_ez_xhi, new_psi_ez_xhi,
            psi_windows["x_hi"], None) if "x_hi" in faces else cpml_state.psi_ez_xhi,
        psi_ex_ylo=store_psi(cpml_state.psi_ex_ylo, new_psi_ex_ylo,
            psi_windows["y_lo"], owned.get("y_lo")) if "y_lo" in faces else cpml_state.psi_ex_ylo,
        psi_ex_yhi=store_psi(cpml_state.psi_ex_yhi, new_psi_ex_yhi,
            psi_windows["y_hi"], owned.get("y_hi")) if "y_hi" in faces else cpml_state.psi_ex_yhi,
        psi_ez_ylo=store_psi(cpml_state.psi_ez_ylo, new_psi_ez_ylo,
            psi_windows["y_lo"], owned.get("y_lo")) if "y_lo" in faces else cpml_state.psi_ez_ylo,
        psi_ez_yhi=store_psi(cpml_state.psi_ez_yhi, new_psi_ez_yhi,
            psi_windows["y_hi"], owned.get("y_hi")) if "y_hi" in faces else cpml_state.psi_ez_yhi,
        psi_ex_zlo=store_psi(cpml_state.psi_ex_zlo, new_psi_ex_zlo,
            psi_windows["z_lo"], owned.get("z_lo")) if "z_lo" in faces else cpml_state.psi_ex_zlo,
        psi_ex_zhi=store_psi(cpml_state.psi_ex_zhi, new_psi_ex_zhi,
            psi_windows["z_hi"], owned.get("z_hi")) if "z_hi" in faces else cpml_state.psi_ex_zhi,
        psi_ey_zlo=store_psi(cpml_state.psi_ey_zlo, new_psi_ey_zlo,
            psi_windows["z_lo"], owned.get("z_lo")) if "z_lo" in faces else cpml_state.psi_ey_zlo,
        psi_ey_zhi=store_psi(cpml_state.psi_ey_zhi, new_psi_ey_zhi,
            psi_windows["z_hi"], owned.get("z_hi")) if "z_hi" in faces else cpml_state.psi_ey_zhi,
    )

    return state, cpml_state


def apply_cpml_h(
    state, cpml_params, cpml_state: CPMLState, grid,
    axes: str = "xyz", materials=None, *, periodic=None, faces=ALL_FACES,
    frame=None, owned=None, h_row_factors=(None, None, None),
) -> tuple:
    """Apply slab-local CPML correction to the selected H-field faces.

    ``faces`` is a static iterable of face names (default: all six),
    intersected with ``axes``. Excluded faces leave their psi unchanged.
    Psi uses field (x, y, z) order; selection is explicit, not inferred
    from array endpoints.

    ``frame`` and ``owned`` have the same window and ownership semantics as
    :func:`apply_cpml_e`. Framed terminal images belong to their own face.

    Accepts either legacy ``CPMLParams`` or ``CPMLAxisParams``.
    When *materials* is provided, uses local mu_r for impedance-matched
    guided-mode absorption.

    Magnetic derivatives lie at half-cell coordinates relative to electric nodes.
    """
    faces = selected_faces(axes, faces)
    n = grid.cpml_layers
    n_x, n_y, n_z = _axis_buffer_depths(grid, n)
    if periodic is None:
        periodic = tuple(a in getattr(grid, "periodic_axes", "") for a in "xyz")
    frame, windows, psi_windows, face_depths = face_windows(state.hx.shape, (n_x, n_y, n_z), frame, periodic, grid)
    faces = faces.intersection(face for face, depth in face_depths.items() if depth)
    owned = {} if owned is None else owned
    from rfx.boundaries.electric_coefficient import coefficient_dt
    dt = coefficient_dt(grid.dt, state.hx.dtype)
    from rfx.model.materials import h_components
    magnetic_materials = materials if hasattr(materials, "mu_r") else None
    if periodic is None:
        periodic = tuple(a in getattr(grid, "periodic_axes", "") for a in "xyz")
    if magnetic_materials is None:
        mu = (1.0, 1.0, 1.0)
    else:
        mu = h_components(magnetic_materials, grid, periodic=periodic)
    ch = tuple(dt / (m * MU_0) for m in mu)

    def _h_face(component, axis, lo):
        arr = ch[component]
        window = windows[f"{'xyz'[axis]}_{'lo' if lo else 'hi'}"]
        if jnp.ndim(arr) != 0:
            arr = arr[window]
        for b, factor in enumerate(h_row_factors):
            if b != component and factor is not None:
                shape = [1, 1, 1]
                shape[b] = -1
                arr = arr * jnp.asarray(factor[window[b]], dtype=arr.dtype).reshape(shape)
        return arr

    if isinstance(cpml_params, CPMLAxisParams) and cpml_params.magnetic is not None:
        cpml_params = cpml_params.magnetic
    if isinstance(cpml_params, CPMLAxisParams):
        px_lo, px_hi = cpml_params.x_lo, cpml_params.x_hi
        py_lo, py_hi = cpml_params.y_lo, cpml_params.y_hi
        pz_lo, pz_hi = cpml_params.z_lo, cpml_params.z_hi
        dx_x_lo, dx_x_hi = cpml_params.dx_x_lo, cpml_params.dx_x_hi
        dx_y_lo, dx_y_hi = cpml_params.dx_y_lo, cpml_params.dx_y_hi
        dz_lo, dz_hi = cpml_params.dz_lo, cpml_params.dz_hi
    else:
        px_lo = py_lo = pz_lo = cpml_params
        px_hi = py_hi = pz_hi = _flip_profile(cpml_params)
        (dx_x_lo, dx_x_hi, dx_y_lo, dx_y_hi, dz_lo, dz_hi) = _get_axis_cell_sizes(grid)

    b_x_lo = _clip_lo(px_lo.b, face_depths["x_lo"], n)[:, None, None]
    c_x_lo = _clip_lo(px_lo.c, face_depths["x_lo"], n)[:, None, None]
    b_x_hi = _clip_hi(px_hi.b, face_depths["x_hi"], n)[:, None, None]
    c_x_hi = _clip_hi(px_hi.c, face_depths["x_hi"], n)[:, None, None]
    b_y_lo = _clip_lo(py_lo.b, face_depths["y_lo"], n)[None, :, None]
    c_y_lo = _clip_lo(py_lo.c, face_depths["y_lo"], n)[None, :, None]
    b_y_hi = _clip_hi(py_hi.b, face_depths["y_hi"], n)[None, :, None]
    c_y_hi = _clip_hi(py_hi.c, face_depths["y_hi"], n)[None, :, None]
    b_zl = _clip_lo(pz_lo.b, face_depths["z_lo"], n)[None, None, :]
    c_zl = _clip_lo(pz_lo.c, face_depths["z_lo"], n)[None, None, :]
    b_zh = _clip_hi(pz_hi.b, face_depths["z_hi"], n)[None, None, :]
    c_zh = _clip_hi(pz_hi.c, face_depths["z_hi"], n)[None, None, :]
    stretched = _stretches(px_lo, px_hi, py_lo, py_hi, pz_lo, pz_hi)
    if stretched:
        k_x_lo = _clip_lo(px_lo.kappa, face_depths["x_lo"], n)[:, None, None]
        k_x_hi = _clip_hi(px_hi.kappa, face_depths["x_hi"], n)[:, None, None]
        k_y_lo = _clip_lo(py_lo.kappa, face_depths["y_lo"], n)[None, :, None]
        k_y_hi = _clip_hi(py_hi.kappa, face_depths["y_hi"], n)[None, :, None]
        k_zl = _clip_lo(pz_lo.kappa, face_depths["z_lo"], n)[None, None, :]
        k_zh = _clip_hi(pz_hi.kappa, face_depths["z_hi"], n)[None, None, :]

    _fdtype = state.hx.dtype
    _work = jnp.promote_types(_fdtype, jnp.float32)
    stored = state
    state = state._replace(
        ex=_curl_operand(state.ex),
        ey=_curl_operand(state.ey),
        ez=_curl_operand(state.ez),
    )
    hx = state.hx.astype(_work)
    terms_hx = []
    hy = state.hy.astype(_work)
    terms_hy = []
    hz = state.hz.astype(_work)
    terms_hz = []


    if "x_lo" in faces:
        ez_xlo = state.ez[windows["x_lo"]]
        ez_shifted_xlo = slab_neighbor(state.ez, 0, face_depths["x_lo"], True, True, frame=frame[0])
        curl_ez_dx_xlo = (ez_shifted_xlo - ez_xlo) / dx_x_lo

        new_psi_hy_xlo = b_x_lo * cpml_state.psi_hy_xlo[psi_windows["x_lo"]] + c_x_lo * curl_ez_dx_xlo
        new_psi_hy_xlo = owned_psi(new_psi_hy_xlo, cpml_state.psi_hy_xlo[psi_windows["x_lo"]], owned.get("x_lo"))
        terms_hy.append((windows["x_lo"], _h_face(1, 0, True) * new_psi_hy_xlo, owned.get("x_lo")))
        if stretched:
            terms_hy.append((windows["x_lo"], _h_face(1, 0, True) * (1.0 / k_x_lo - 1.0) * curl_ez_dx_xlo, owned.get("x_lo")))
    else:
        new_psi_hy_xlo = cpml_state.psi_hy_xlo

    if "x_hi" in faces:
        ez_xhi = state.ez[windows["x_hi"]]
        ez_shifted_xhi = slab_neighbor(state.ez, 0, face_depths["x_hi"], False, True, frame=frame[0])
        curl_ez_dx_xhi = (ez_shifted_xhi - ez_xhi) / dx_x_hi

        new_psi_hy_xhi = b_x_hi * cpml_state.psi_hy_xhi[psi_windows["x_hi"]] + c_x_hi * curl_ez_dx_xhi
        new_psi_hy_xhi = owned_psi(new_psi_hy_xhi, cpml_state.psi_hy_xhi[psi_windows["x_hi"]], owned.get("x_hi"))
        terms_hy.append((windows["x_hi"], _h_face(1, 0, False) * new_psi_hy_xhi, owned.get("x_hi")))
        if stretched:
            terms_hy.append((windows["x_hi"], _h_face(1, 0, False) * (1.0 / k_x_hi - 1.0) * curl_ez_dx_xhi, owned.get("x_hi")))
    else:
        new_psi_hy_xhi = cpml_state.psi_hy_xhi

    if "x_lo" in faces:
        ey_xlo = state.ey[windows["x_lo"]]
        ey_shifted_xlo = slab_neighbor(state.ey, 0, face_depths["x_lo"], True, True, frame=frame[0])
        curl_ey_dx_xlo = (ey_shifted_xlo - ey_xlo) / dx_x_lo

        new_psi_hz_xlo = b_x_lo * cpml_state.psi_hz_xlo[psi_windows["x_lo"]] + c_x_lo * curl_ey_dx_xlo
        new_psi_hz_xlo = owned_psi(new_psi_hz_xlo, cpml_state.psi_hz_xlo[psi_windows["x_lo"]], owned.get("x_lo"))
        terms_hz.append((windows["x_lo"], -_h_face(2, 0, True) * new_psi_hz_xlo, owned.get("x_lo")))
        if stretched:
            terms_hz.append((windows["x_lo"], -_h_face(2, 0, True) * (1.0 / k_x_lo - 1.0) * curl_ey_dx_xlo, owned.get("x_lo")))
    else:
        new_psi_hz_xlo = cpml_state.psi_hz_xlo

    if "x_hi" in faces:
        ey_xhi = state.ey[windows["x_hi"]]
        ey_shifted_xhi = slab_neighbor(state.ey, 0, face_depths["x_hi"], False, True, frame=frame[0])
        curl_ey_dx_xhi = (ey_shifted_xhi - ey_xhi) / dx_x_hi

        new_psi_hz_xhi = b_x_hi * cpml_state.psi_hz_xhi[psi_windows["x_hi"]] + c_x_hi * curl_ey_dx_xhi
        new_psi_hz_xhi = owned_psi(new_psi_hz_xhi, cpml_state.psi_hz_xhi[psi_windows["x_hi"]], owned.get("x_hi"))
        terms_hz.append((windows["x_hi"], -_h_face(2, 0, False) * new_psi_hz_xhi, owned.get("x_hi")))
        if stretched:
            terms_hz.append((windows["x_hi"], -_h_face(2, 0, False) * (1.0 / k_x_hi - 1.0) * curl_ey_dx_xhi, owned.get("x_hi")))
    else:
        new_psi_hz_xhi = cpml_state.psi_hz_xhi


    if "y_lo" in faces:
        ez_ylo = state.ez[windows["y_lo"]]
        ez_shifted_ylo = slab_neighbor(state.ez, 1, face_depths["y_lo"], True, True, frame=frame[1])
        curl_ez_dy_ylo = (ez_shifted_ylo - ez_ylo) / dx_y_lo


        new_psi_hx_ylo = b_y_lo * cpml_state.psi_hx_ylo[psi_windows["y_lo"]] + c_y_lo * curl_ez_dy_ylo
        terms_hx.append((windows["y_lo"], -_h_face(0, 1, True) * new_psi_hx_ylo, owned.get("y_lo")))
        if stretched:
            kappa_corr_hx_ylo = (1.0 / k_y_lo - 1.0) * curl_ez_dy_ylo
            terms_hx.append((windows["y_lo"], -_h_face(0, 1, True) * kappa_corr_hx_ylo, owned.get("y_lo")))
    else:
        new_psi_hx_ylo = cpml_state.psi_hx_ylo

    if "y_hi" in faces:
        ez_yhi = state.ez[windows["y_hi"]]
        ez_shifted_yhi = slab_neighbor(state.ez, 1, face_depths["y_hi"], False, True, frame=frame[1])
        curl_ez_dy_yhi = (ez_shifted_yhi - ez_yhi) / dx_y_hi


        new_psi_hx_yhi = b_y_hi * cpml_state.psi_hx_yhi[psi_windows["y_hi"]] + c_y_hi * curl_ez_dy_yhi
        terms_hx.append((windows["y_hi"], -_h_face(0, 1, False) * new_psi_hx_yhi, owned.get("y_hi")))
        if stretched:
            kappa_corr_hx_yhi = (1.0 / k_y_hi - 1.0) * curl_ez_dy_yhi
            terms_hx.append((windows["y_hi"], -_h_face(0, 1, False) * kappa_corr_hx_yhi, owned.get("y_hi")))
    else:
        new_psi_hx_yhi = cpml_state.psi_hx_yhi

    if "y_lo" in faces:
        ex_ylo = state.ex[windows["y_lo"]]
        ex_shifted_ylo = slab_neighbor(state.ex, 1, face_depths["y_lo"], True, True, frame=frame[1])
        curl_ex_dy_ylo = (ex_shifted_ylo - ex_ylo) / dx_y_lo


        new_psi_hz_ylo = b_y_lo * cpml_state.psi_hz_ylo[psi_windows["y_lo"]] + c_y_lo * curl_ex_dy_ylo
        terms_hz.append((windows["y_lo"], _h_face(2, 1, True) * new_psi_hz_ylo, owned.get("y_lo")))
        if stretched:
            kappa_corr_hz_ylo = (1.0 / k_y_lo - 1.0) * curl_ex_dy_ylo
            terms_hz.append((windows["y_lo"], _h_face(2, 1, True) * kappa_corr_hz_ylo, owned.get("y_lo")))
    else:
        new_psi_hz_ylo = cpml_state.psi_hz_ylo

    if "y_hi" in faces:
        ex_yhi = state.ex[windows["y_hi"]]
        ex_shifted_yhi = slab_neighbor(state.ex, 1, face_depths["y_hi"], False, True, frame=frame[1])
        curl_ex_dy_yhi = (ex_shifted_yhi - ex_yhi) / dx_y_hi


        new_psi_hz_yhi = b_y_hi * cpml_state.psi_hz_yhi[psi_windows["y_hi"]] + c_y_hi * curl_ex_dy_yhi
        terms_hz.append((windows["y_hi"], _h_face(2, 1, False) * new_psi_hz_yhi, owned.get("y_hi")))
        if stretched:
            kappa_corr_hz_yhi = (1.0 / k_y_hi - 1.0) * curl_ex_dy_yhi
            terms_hz.append((windows["y_hi"], _h_face(2, 1, False) * kappa_corr_hz_yhi, owned.get("y_hi")))
    else:
        new_psi_hz_yhi = cpml_state.psi_hz_yhi


    if "z_lo" in faces:
        ey_zlo = state.ey[windows["z_lo"]]
        ey_shifted_zlo = slab_neighbor(state.ey, 2, face_depths["z_lo"], True, True, frame=frame[2])
        curl_ey_dz_zlo = (ey_shifted_zlo - ey_zlo) / dz_lo


        new_psi_hx_zlo = b_zl * cpml_state.psi_hx_zlo[psi_windows["z_lo"]] + c_zl * curl_ey_dz_zlo
        terms_hx.append((windows["z_lo"], _h_face(0, 2, True) * new_psi_hx_zlo, owned.get("z_lo")))
        if stretched:
            kappa_corr_hx_zlo = (1.0 / k_zl - 1.0) * curl_ey_dz_zlo
            terms_hx.append((windows["z_lo"], _h_face(0, 2, True) * kappa_corr_hx_zlo, owned.get("z_lo")))
    else:
        new_psi_hx_zlo = cpml_state.psi_hx_zlo

    if "z_hi" in faces:
        ey_zhi = state.ey[windows["z_hi"]]
        ey_shifted_zhi = slab_neighbor(state.ey, 2, face_depths["z_hi"], False, True, frame=frame[2])
        curl_ey_dz_zhi = (ey_shifted_zhi - ey_zhi) / dz_hi


        new_psi_hx_zhi = b_zh * cpml_state.psi_hx_zhi[psi_windows["z_hi"]] + c_zh * curl_ey_dz_zhi
        terms_hx.append((windows["z_hi"], _h_face(0, 2, False) * new_psi_hx_zhi, owned.get("z_hi")))
        if stretched:
            kappa_corr_hx_zhi = (1.0 / k_zh - 1.0) * curl_ey_dz_zhi
            terms_hx.append((windows["z_hi"], _h_face(0, 2, False) * kappa_corr_hx_zhi, owned.get("z_hi")))
    else:
        new_psi_hx_zhi = cpml_state.psi_hx_zhi

    if "z_lo" in faces:
        ex_zlo = state.ex[windows["z_lo"]]
        ex_shifted_zlo = slab_neighbor(state.ex, 2, face_depths["z_lo"], True, True, frame=frame[2])
        curl_ex_dz_zlo = (ex_shifted_zlo - ex_zlo) / dz_lo


        new_psi_hy_zlo = b_zl * cpml_state.psi_hy_zlo[psi_windows["z_lo"]] + c_zl * curl_ex_dz_zlo
        terms_hy.append((windows["z_lo"], -_h_face(1, 2, True) * new_psi_hy_zlo, owned.get("z_lo")))
        if stretched:
            kappa_corr_hy_zlo = (1.0 / k_zl - 1.0) * curl_ex_dz_zlo
            terms_hy.append((windows["z_lo"], -_h_face(1, 2, True) * kappa_corr_hy_zlo, owned.get("z_lo")))
    else:
        new_psi_hy_zlo = cpml_state.psi_hy_zlo

    if "z_hi" in faces:
        ex_zhi = state.ex[windows["z_hi"]]
        ex_shifted_zhi = slab_neighbor(state.ex, 2, face_depths["z_hi"], False, True, frame=frame[2])
        curl_ex_dz_zhi = (ex_shifted_zhi - ex_zhi) / dz_hi


        new_psi_hy_zhi = b_zh * cpml_state.psi_hy_zhi[psi_windows["z_hi"]] + c_zh * curl_ex_dz_zhi
        terms_hy.append((windows["z_hi"], -_h_face(1, 2, False) * new_psi_hy_zhi, owned.get("z_hi")))
        if stretched:
            kappa_corr_hy_zhi = (1.0 / k_zh - 1.0) * curl_ex_dz_zhi
            terms_hy.append((windows["z_hi"], -_h_face(1, 2, False) * kappa_corr_hy_zhi, owned.get("z_hi")))
    else:
        new_psi_hy_zhi = cpml_state.psi_hy_zhi


    state = stored._replace(
        hx=apply_ordered(hx, terms_hx).astype(_fdtype),
        hy=apply_ordered(hy, terms_hy).astype(_fdtype),
        hz=apply_ordered(hz, terms_hz).astype(_fdtype),
    )
    cpml_state = cpml_state._replace(
        psi_hy_xlo=store_psi(cpml_state.psi_hy_xlo, new_psi_hy_xlo,
            psi_windows["x_lo"], None) if "x_lo" in faces else cpml_state.psi_hy_xlo,
        psi_hy_xhi=store_psi(cpml_state.psi_hy_xhi, new_psi_hy_xhi,
            psi_windows["x_hi"], None) if "x_hi" in faces else cpml_state.psi_hy_xhi,
        psi_hz_xlo=store_psi(cpml_state.psi_hz_xlo, new_psi_hz_xlo,
            psi_windows["x_lo"], None) if "x_lo" in faces else cpml_state.psi_hz_xlo,
        psi_hz_xhi=store_psi(cpml_state.psi_hz_xhi, new_psi_hz_xhi,
            psi_windows["x_hi"], None) if "x_hi" in faces else cpml_state.psi_hz_xhi,
        psi_hx_ylo=store_psi(cpml_state.psi_hx_ylo, new_psi_hx_ylo,
            psi_windows["y_lo"], owned.get("y_lo")) if "y_lo" in faces else cpml_state.psi_hx_ylo,
        psi_hx_yhi=store_psi(cpml_state.psi_hx_yhi, new_psi_hx_yhi,
            psi_windows["y_hi"], owned.get("y_hi")) if "y_hi" in faces else cpml_state.psi_hx_yhi,
        psi_hz_ylo=store_psi(cpml_state.psi_hz_ylo, new_psi_hz_ylo,
            psi_windows["y_lo"], owned.get("y_lo")) if "y_lo" in faces else cpml_state.psi_hz_ylo,
        psi_hz_yhi=store_psi(cpml_state.psi_hz_yhi, new_psi_hz_yhi,
            psi_windows["y_hi"], owned.get("y_hi")) if "y_hi" in faces else cpml_state.psi_hz_yhi,
        psi_hx_zlo=store_psi(cpml_state.psi_hx_zlo, new_psi_hx_zlo,
            psi_windows["z_lo"], owned.get("z_lo")) if "z_lo" in faces else cpml_state.psi_hx_zlo,
        psi_hx_zhi=store_psi(cpml_state.psi_hx_zhi, new_psi_hx_zhi,
            psi_windows["z_hi"], owned.get("z_hi")) if "z_hi" in faces else cpml_state.psi_hx_zhi,
        psi_hy_zlo=store_psi(cpml_state.psi_hy_zlo, new_psi_hy_zlo,
            psi_windows["z_lo"], owned.get("z_lo")) if "z_lo" in faces else cpml_state.psi_hy_zlo,
        psi_hy_zhi=store_psi(cpml_state.psi_hy_zhi, new_psi_hy_zhi,
            psi_windows["z_hi"], owned.get("z_hi")) if "z_hi" in faces else cpml_state.psi_hy_zhi,
    )

    return state, cpml_state
