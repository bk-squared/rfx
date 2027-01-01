"""Yee cell FDTD update equations — pure JAX functions.

All functions are jax.jit-compatible and operate on explicit state arrays.
No hidden mutable state.
``EPS_0`` is vacuum permittivity in farads per metre and ``MU_0`` is vacuum permeability in henries per metre.
"""

from __future__ import annotations

import platform
from functools import partial, wraps
from typing import Any, NamedTuple

from rfx._internal import _realized
from rfx.core.jax_utils import eager_setup, setup_zeros

import jax
import jax.numpy as jnp
import numpy as np


class FDTDState(NamedTuple):
    """Complete FDTD simulation state at one timestep."""

    ex: jnp.ndarray
    ey: jnp.ndarray
    ez: jnp.ndarray
    hx: jnp.ndarray
    hy: jnp.ndarray
    hz: jnp.ndarray
    step: jnp.ndarray


class CellComponents(NamedTuple):
    """Diagonal cell values for Ex, Ey and Ez in Simulation.forward.

    Each array has grid.shape. Each E edge averages its own component's
    values over the incident cells, including on a graded mesh.
    """

    x: jnp.ndarray
    y: jnp.ndarray
    z: jnp.ndarray


class MaterialArrays(NamedTuple):
    """Material property arrays on the grid.

    ``eps_r`` and ``sigma`` are VOLUME properties of the cell, and an E component takes the mean of them over the four
    cells its edge touches.
    When supplied, ``eps_r_cells_xyz`` or ``sigma_cells_xyz`` replaces that
    cell array for each axis. Component arrays contain only volume values.
    A lumped element is not a volume: a port's 50 ohm load, an RLC resistor or
    capacitor is a device across ONE edge, folded into the cell's sigma / eps_r
    as an equivalent so that the old cell-owned update produced the right edge
    conductance. Averaging it would divide it among four cells and spread it
    over twelve edges (measured: a 50 ohm wire port then read |S11| = 0.20
    instead of 1/3, and a lumped port in a CPML dielectric read |S11| = 1.86,
    non-physical).

    The stamp is recorded once, in the two ``*_lumped`` records, PER E COMPONENT.
    ``eps_r`` / ``sigma`` never contain it: a sum of a volume and a large stamp
    rounds the volume away in float32. :func:`cell_totals` forms that sum for a reader that wants it. A record is ``None`` (no
    stamp anywhere) or a 3-tuple ``(x, y, z)`` whose entry ``c`` is ``None``
    or a grid-shaped array holding the stamps of the elements that sit on
    component ``c``'s edge. :func:`component_e_materials` averages the volume
    and adds each stamp at its own cell, to
    ITS OWN component only. Adding a component-less record back to all three would mean a 50 ohm port on Ez was also a
    50 ohm resistor on
    the Ex and Ey edges leaving its node (a centre-fed dipole's resonance
    +0.34 % at lambda/43, the feed-tip radial field pinned to 0.03 of the gap
    field on the two loaded sides against 0.37 on the free one).
    ``None`` is bit-identical to averaging ``eps_r`` and ``sigma`` outright.

    ``sigma_film`` is the edge-owned conductivity of declared films. It is
    not contained in ``sigma``: it is added after the edge mean and never
    subtracted. Its optional per-component tuple has the lumped record's form.

    ``wire_factors`` pairs the electric and magnetic corrections of PEC
    filaments. Both apply after volume averaging. A pin's ``mu_r_wire``
    increment and a wire on the same face use the larger permeability.

    Every RLC element's ``D0`` (series and parallel) reads its own edge
    through ``rfx.lumped.edge_update_denominator`` -> ``cell_component_e_materials``.
    Slab bookkeeping that needs cell-owned values uses
    :func:`cell_owned_component_materials` to exclude
    the other components' stamps. The dispersive Debye/Lorentz coefficients
    take :func:`component_e_materials` per component like the plain update.
    ``sigma`` is measured in siemens per metre.
    """

    eps_r: jnp.ndarray
    sigma: jnp.ndarray
    mu_r: jnp.ndarray
    sigma_lumped: object = None
    eps_r_lumped: object = None
    mu_r_wire: object = None
    components: object = None
    edge_keep: object = None
    sigma_film: object = None
    eps_r_cells_xyz: CellComponents | None = None
    sigma_cells_xyz: CellComponents | None = None
    wire_factors: Any = None


def electric_cells(materials, name, axis=None):
    """The volume cells: one array per component when supplied, else the single one."""
    values = getattr(materials, name + "_cells_xyz", None)
    if values is None:
        return getattr(materials, name)
    return values if axis is None else values[axis]


def cell_totals(materials, name):
    """The single cell array plus every stamp at its cell. The volume's digits
    below the float spacing of a large stamp are lost, so no update reads it."""
    stamp = lumped_total(getattr(materials, name + "_lumped", None))
    cells = getattr(materials, name)
    return cells if stamp is None else cells + stamp


def face_permeability(lo, hi, widths=None):
    """Harmonic permeability on an H face, with both cell tangents at a tie."""
    return eager_setup(_face_permeability, lo, hi, widths)


def _face_permeability(xp, lo, hi, widths):
    @jax.custom_jvp
    def exact_equal(lo, hi, mean):
        return jnp.where(lo == hi, hi, mean)

    @exact_equal.defjvp
    def exact_equal_jvp(primals, tangents):
        return exact_equal(*primals), tangents[2]

    if widths is None:
        mean = 2 / (1 / lo + 1 / hi)
    else:
        lo_d, hi_d = widths
        mean = (lo_d + hi_d) / (lo_d / lo + hi_d / hi)
    return np.where(lo == hi, hi, mean) if xp is np else exact_equal(lo, hi, mean)


def _face_means(xp, mu, periodic, high_wall, cell_sizes):
    """The three volume means of :func:`component_h_materials`."""
    mu = _material_wall_view(mu, high_wall, array_module=xp)
    volume = []
    for axis in range(3):
        lo = _material_bwd_neighbour(mu, axis, periodic, high_wall=high_wall, array_module=xp)
        face_widths = None
        if cell_sizes is not None:
            widths = cell_sizes[axis]
            if widths.shape[0] == mu.shape[axis] - 1:
                widths = xp.concatenate((widths, widths[-1:]))
            shape = [1, 1, 1]
            shape[axis] = widths.shape[0]
            hi_d = _material_wall_view(widths.reshape(shape), high_wall, array_module=xp)
            lo_d = _material_bwd_neighbour(hi_d, axis, periodic, high_wall=high_wall, array_module=xp)
            face_widths = (lo_d, hi_d)
        volume.append(_face_permeability(xp, lo, mu, face_widths))
    return tuple(volume)


def component_h_materials(materials, periodic=(False, False, False), *, high_wall: tuple[bool, bool, bool], cell_sizes=None):
    """Relative permeability at Hx, Hy, Hz, including local wire contours.

    Each component lies on the face between its own-axis backward cell and
    the cell at its index. Average their inverse permeabilities with their
    cell lengths. ``cell_sizes`` contains the three primal-cell width arrays;
    omitted widths mean a uniform mesh. Equal cells retain their exact bits.
    Wire contour increments are added after this volume-material mean.
    """
    parts = getattr(materials, "mu_r_wire", None)
    mu = materials.mu_r
    if jnp.ndim(mu) == 0:
        volume = (mu,) * 3
    else:
        widths = None if cell_sizes is None else tuple(map(jnp.asarray, cell_sizes))
        volume = eager_setup(lambda xp, mu, high_wall, widths: _face_means(xp, mu, periodic, high_wall, widths),
                             mu, _walls_off_periodic(high_wall, periodic), widths)
    factors = getattr(materials, "wire_factors", None)
    if factors is not None:
        from rfx.model.thin_wire import magnetic_increments
        parts = magnetic_increments(volume, lumped_components(parts), factors)
    if parts is None:
        return volume
    if not isinstance(parts, (tuple, list)) or len(parts) != 3:
        raise TypeError("mu_r_wire must be None or a (Hx, Hy, Hz) tuple of arrays/None")
    return tuple(m if p is None else m + p for m, p in zip(volume, parts))


_LUMPED_AXIS = {"ex": 0, "ey": 1, "ez": 2}


def lumped_axis(component) -> int:
    """The axis index ``0/1/2`` of an E component name (``"ex"/"ey"/"ez"``)."""
    try:
        return _LUMPED_AXIS[str(component).lower()]
    except KeyError:
        raise ValueError(
            f"a lumped stamp sits on one E edge: component must be 'ex', 'ey' "
            f"or 'ez', got {component!r}") from None


def lumped_components(record):
    """The ``(x, y, z)`` entries of a lumped record.

    ``None`` (no stamp anywhere) gives ``(None, None, None)``. A 3-tuple (or
    list) is returned as a tuple. Anything else -- in particular a bare array,
    a component-less record that would load all three E edges -- is
    refused, so a caller written for the old record cannot silently keep the
    old rule.
    """
    if record is None:
        return (None, None, None)
    if isinstance(record, (tuple, list)) and len(record) == 3:
        return tuple(record)
    raise TypeError(
        "a lumped record is per E component: None or a 3-tuple "
        "(x, y, z) of arrays / None, one entry per component the stamp loads; "
        f"got {type(record).__name__}. Stamp through "
        "rfx.sources.sources.stamp_lumped_sigma / stamp_lumped_eps with the "
        "element's component.")


def lumped_total(record):
    """The sum of a record's per-component stamps, or ``None`` when the record holds no stamp. One component is
    returned as-is, so a single-component record costs no arithmetic."""
    total = None
    for part in lumped_components(record):
        if part is not None:
            total = part if total is None else total + part
    return total


MAGNETIC_WALL_MU_R = 1e12


def entered_permeability(materials):
    """Relative permeability of the cells a wave enters.

    A cell at ``MAGNETIC_WALL_MU_R`` holds no magnetic field. It is a wall, so
    it reads 1 wherever the permeability stands for a wave speed.
    """
    return eager_setup(lambda xp, mu: xp.where(xp.abs(mu) < 0.5 * MAGNETIC_WALL_MU_R, mu, 1.0), materials.mu_r)


def add_lumped_eps(eps_components, record, *, inverse=False):
    """Add each capacitor to its own E edge after volume averaging.

    ``eps_components`` must contain only the volume contribution, after
    any smoothing or conformal correction. Call once for the completed
    array, so neither the volume average nor a conformal weight acts on
    the lumped device. ``None`` leaves the ordinary material update active.

    For an inverse tensor, inv/(1 + inv*stamp) = 1/(1/inv + stamp).
    This adds to permittivity before inversion and leaves PEC inv=0 at zero.
    """
    if eps_components is None:
        return None
    out = []
    for eps, stamp in zip(eps_components, lumped_components(record)):
        if stamp is None:
            out.append(eps)
        elif inverse:
            out.append(eps / (1.0 + eps * stamp))
        else:
            out.append(eps + stamp)
    return tuple(out)


def map_lumped(record, fn):
    """Apply ``fn`` to every array of a lumped record, keeping its shape:
    ``None`` stays ``None``, a ``None`` component stays ``None``. For readers
    that slice, pad, shard or cast the material arrays."""
    if record is None:
        return None
    return tuple(None if part is None else fn(part)
                 for part in lumped_components(record))


def add_film(sigma_components, materials):
    """Add each declared film to its own E component after the volume mean."""
    return tuple(s if f is None else s + f for s, f in zip(
        sigma_components, lumped_components(materials.sigma_film)))


def cell_owned_component_materials(materials):
    """Per-component ``(eps_r, sigma)`` for a CELL-OWNED lane.

    This returns, per component ``c``, the cell's volume plus the stamps of
    component ``c``: the volume stays cell-owned (that lane's rule) and each lumped element loads its
    own edge only. With no record it returns ``(eps_r,)*3, (sigma,)*3``.
    """
    if any(getattr(materials, f, None) is not None for f in ("eps_r_cells_xyz", "sigma_cells_xyz")):
        raise ValueError("CellComponents needs edge averaging. Use component_e_materials.")
    def per_component(volume, record):
        return tuple(volume if part is None else volume + part for part in lumped_components(record))

    return (per_component(materials.eps_r, getattr(materials, "eps_r_lumped", None)),
            add_film(per_component(materials.sigma, getattr(materials, "sigma_lumped", None)), materials))


def init_state(shape: tuple[int, int, int], *, field_dtype=jnp.float32) -> FDTDState:
    """Initialize zero-valued FDTD state.

    Parameters
    ----------
    shape : (Nx, Ny, Nz)
    field_dtype : jnp dtype
        Data type for field arrays.  Use ``jnp.float16`` for mixed-
        precision mode (material coefficients and accumulators stay
        float32; only field storage is reduced).
    """
    zeros = setup_zeros(shape, field_dtype)
    return FDTDState(
        ex=zeros, ey=zeros, ez=zeros,
        hx=zeros, hy=zeros, hz=zeros,
        step=setup_zeros((), jnp.int32),
    )


def ade_state_dtype(field_dtype=None):
    """Dtype for a dispersion ADE polarization carry, given the field dtype.

    One policy, shared by ``rfx.materials.debye.init_debye`` and
    ``rfx.materials.lorentz.init_lorentz`` (allocation); the matching scan
    bodies derive their output dtype from the carry they were handed, so the
    ``lax.scan`` carry closes.

    ``promote_types(field_dtype, float32)`` — PROMOTE, never pin, never a bare
    copy of the field dtype:

    * float16 (``precision="mixed"``) -> float32.  The float32 floor is
      mandatory: P is a recursive accumulator (``P^{n+1}`` is built from
      ``P^n``/``P^{n-1}``), and float16's 11-bit mantissa would destroy it.
      ``precision="mixed"`` promises float16 FIELDS with float32 accumulation.
    * float32 (the default)             -> float32.  Unchanged, x64 or not.
    * float64 (``precision="float64"``) -> float64.  The hard float32 pin this
      replaces is what made any Debye/Lorentz/Drude pole crash there.
    * complex64                         -> complex64.  A flat float32 pin
      would silently drop the imaginary part; ``promote_types`` preserves it.

    ``field_dtype=None`` (a caller that does not thread the field dtype)
    falls back to the ambient default float with the same float32 floor —
    the ``rfx.lumped.init_rlc_state`` policy — so the carry
    tracks ``jax_enable_x64`` instead of pinning under it.

    The float64 row needs x64 actually enabled: the ``jnp.result_type``
    wrapper clamps an unavailable float64 back to float32, so this returns a
    dtype that is allocatable rather than one ``jnp.zeros`` would silently
    truncate. Same clamp, and same wrapper, as ``farfield.ntff_accum_dtype``;
    it is the documented ``precision="float64"``-without-x64 footgun that
    ``preflight()`` reports as ``precision_float64_without_x64``.

    NOTE the complex row is a policy statement, not a supported lane: the
    dispersive branches of ``update_e_dispersive`` ignore the Bloch phase, so oblique-Bloch + dispersion is unsupported
    and still raises a
    carry-dtype mismatch rather than closing on wrong physics.
    """
    base = jnp.result_type(float) if field_dtype is None else jnp.dtype(field_dtype)
    return jnp.result_type(jnp.promote_types(base, jnp.float32))


def init_materials(shape: tuple[int, int, int]) -> MaterialArrays:
    """Initialize free-space material arrays."""
    ones = jnp.ones(shape, dtype=jnp.float32)
    return MaterialArrays(
        eps_r=ones,
        sigma=jnp.zeros(shape, dtype=jnp.float32),
        mu_r=ones,
    )


EPS_0 = 8.8541878128e-12
MU_0 = 1.25663706212e-6


def _shift_fwd(arr, axis):
    """arr[i+1] with zero at the last position (replaces roll(arr, -1, axis))."""
    pad_widths = [(0, 0)] * arr.ndim
    pad_widths[axis] = (0, 1)
    padded = jnp.pad(arr, pad_widths)
    slices = [slice(None)] * arr.ndim
    slices[axis] = slice(1, None)
    return padded[tuple(slices)]


def _shift_bwd(arr, axis):
    """arr[i-1] with zero at the first position (replaces roll(arr, +1, axis))."""
    pad_widths = [(0, 0)] * arr.ndim
    pad_widths[axis] = (1, 0)
    padded = jnp.pad(arr, pad_widths)
    slices = [slice(None)] * arr.ndim
    slices[axis] = slice(None, -1)
    return padded[tuple(slices)]


_C4_NEAR = 9.0 / 8.0
_C4_FAR = -1.0 / 24.0


def _ribbon_2nd(d4, d2, axis):
    """Second-order rows for a bare kernel call that names no walls.

    The first and last two slices revert to the second-order difference.
    The two staggered curls are not transposes of each other there, so a model
    with walls passes ``boundary`` and uses ``_pec4_difference``.
    """
    lead = [slice(None)] * d4.ndim
    lead[axis] = slice(0, 2)
    trail = [slice(None)] * d4.ndim
    trail[axis] = slice(-2, None)
    d4 = d4.at[tuple(lead)].set(d2[tuple(lead)])
    d4 = d4.at[tuple(trail)].set(d2[tuple(trail)])
    return d4


def _pec_pair(boundary, axis):
    """Whether metal walls, with or without loss, close both ends of ``axis``."""
    if boundary is None or boundary.periodic[axis]:
        return False
    a = "xyz"[axis]
    return {f"{a}_lo", f"{a}_hi"} <= boundary.pec_faces


def _pec4_difference(field, axis, *, forward):
    """Fourth-order difference between two metal walls, all rows.

    N cells store N+1 rows. Tangential E sits on nodes 0..N and is odd about its
    wall value, which is zero on PEC and finite on a wall with loss. Tangential H
    sits in gaps 0..N-1 and is even about the walls; row N is a stored ghost and
    is not read. The two differences are exact negative transposes, wall rows
    included, which keeps the closed box reciprocal and its energy balanced.
    """
    rows = jnp.moveaxis(field, axis, 0)
    if rows.shape[0] < 2:
        return jnp.zeros_like(field)
    if forward:
        inner, low, high = rows, 2 * rows[:1] - rows[1:2], 2 * rows[-1:] - rows[-2:-1]
    else:
        inner = rows[:-1]
        low, high = inner[:1], inner[-1:]
    extended = jnp.concatenate((low, inner, high), axis=0)
    values = _C4_NEAR * (inner[1:] - inner[:-1]) + _C4_FAR * (extended[3:] - extended[:-3])
    if forward:
        parts = (values, jnp.zeros_like(rows[:1]))
    else:
        near = _C4_NEAR + 2 * _C4_FAR
        parts = (near * extended[1:2] + _C4_FAR * extended[2:3], values,
                 -(near * extended[-2:-1] + _C4_FAR * extended[-3:-2]))
    return jnp.moveaxis(jnp.concatenate(parts, axis=0), 0, axis)


def _metal4_difference(field, axis, free, *, wrap, forward):
    """Fourth-order difference on lines that metal inside the box cuts.

    ``free`` is 1 on an E edge in free space, 0 on metal and between them where
    the metal is partial. With D the second-order difference, E is read through
    D (1 + free D'D / 24) and H through its exact negative transpose. No product
    of the two crosses an edge where ``free`` is 0, so a closed sheet separates
    its sides. On an empty line these are the wide stencil and the wall rows of
    ``_pec4_difference``.
    """
    rows, open_edge = jnp.moveaxis(field, axis, 0), jnp.moveaxis(free, axis, 0)
    if wrap:
        def up(e):
            return jnp.roll(e, -1, 0) - e

        def down(h):
            return h - jnp.roll(h, 1, 0)
    else:
        if rows.shape[0] < 2:
            return jnp.zeros_like(field)
        open_edge = open_edge.at[0].set(0).at[-1].set(0)

        def up(e):
            return jnp.concatenate((e[1:] - e[:-1], jnp.zeros_like(e[:1])), axis=0)

        def down(h):
            return jnp.concatenate((h[:1], h[1:-1] - h[:-2], -h[-2:-1]), axis=0)
    if forward:
        first = up(rows)
        out = first + _C4_FAR * up(open_edge * down(first))
    else:
        first = down(rows)
        out = first + _C4_FAR * down(up(open_edge * first))
    return jnp.moveaxis(out, 0, axis)


def _cut_by_metal(boundary, periodic, axis):
    """Whether ``axis`` wraps, for the lines that metal inside the box cuts."""
    if not periodic[axis] and not _pec_pair(boundary, axis):
        raise NotImplementedError("stencil_order=4 beside metal needs a periodic axis or a PEC wall at each end")
    return periodic[axis]


def _diff_fwd_o(arr, axis, periodic, order, bloch=None, *, boundary=None, free=None):
    """Forward staggered first difference (f[i+1]-f[i] family), at i+1/2; the
    caller divides by dx. order=2 is byte-identical to ``_shift_fwd(arr)-arr``
    when ``bloch is None``.

    ``bloch`` (oblique-periodic Bloch field-transformation): a length-3
    tuple of per-axis complex phases ``exp(-j·k_axis·dx)``.  On a PERIODIC axis
    the forward-rolled neighbour is multiplied by ``bloch[axis]`` so the plain
    ``jnp.roll`` wrap represents the exact discrete Yee derivative of a wave with
    transverse wavenumber ``k_axis``.  ``bloch=None`` (default) leaves the real
    path untouched; ``bloch`` is only threaded on order-2 (guarded upstream)."""
    if order == 2:
        if periodic[axis]:
            nxt = jnp.roll(arr, -1, axis)
            if bloch is not None:
                nxt = nxt * bloch[axis]
            return nxt - arr
        return _shift_fwd(arr, axis) - arr
    if free is not None:
        return _metal4_difference(arr, axis, free, wrap=_cut_by_metal(boundary, periodic, axis), forward=True)
    if periodic[axis]:
        near = jnp.roll(arr, -1, axis) - arr
        far = jnp.roll(arr, -2, axis) - jnp.roll(arr, 1, axis)
        return _C4_NEAR * near + _C4_FAR * far
    if _pec_pair(boundary, axis):
        return _pec4_difference(arr, axis, forward=True)
    near = _shift_fwd(arr, axis) - arr
    far = _shift_fwd(_shift_fwd(arr, axis), axis) - _shift_bwd(arr, axis)
    return _ribbon_2nd(_C4_NEAR * near + _C4_FAR * far, near, axis)


def _require_pmc_stencil(order, boundary):
    if order != 2 and boundary is not None and boundary.pmc_faces:
        raise NotImplementedError("PMC magnetic image: far neighbors require stencil_order=2")


def _diff_bwd_o(arr, axis, periodic, order, bloch=None, *, boundary=None, frame=None, owned=None, free=None):
    """Backward staggered first difference (f[i]-f[i-1] family), at i-1/2; the
    caller divides by dx. order=2 is byte-identical to ``arr-_shift_bwd(arr)``
    when ``bloch is None``.

    For the Bloch field-transformation the BACKWARD-rolled neighbour
    carries the CONJUGATE phase ``exp(+j·k_axis·dx)`` (``bloch[axis].conjugate()``),
    the exact discrete adjoint of the forward stagger.  See ``_diff_fwd_o``."""
    if boundary is not None:
        periodic = boundary.periodic
    _require_pmc_stencil(order, boundary)
    if order == 4 and (free is not None or _pec_pair(boundary, axis)):
        if frame is not None or owned is not None:
            raise NotImplementedError("stencil_order=4 between PEC walls needs the whole axis in one array")
        if free is not None:
            return _metal4_difference(arr, axis, free, wrap=_cut_by_metal(boundary, periodic, axis), forward=False)
        return _pec4_difference(arr, axis, forward=False)
    back = h_neighbor(arr, axis, periodic=periodic, boundary=boundary, frame=frame, owned=owned)
    if order == 2:
        if periodic[axis] and bloch is not None:
            back = back * bloch[axis].conjugate()
        return arr - back

    if periodic[axis]:
        near = arr - back
        far = jnp.roll(arr, -1, axis) - jnp.roll(arr, 2, axis)
        return _C4_NEAR * near + _C4_FAR * far
    near = arr - back
    far = _shift_fwd(arr, axis) - _shift_bwd(_shift_bwd(arr, axis), axis)
    return _ribbon_2nd(_C4_NEAR * near + _C4_FAR * far, near, axis)


class CurlBoundary(NamedTuple):
    """Realized terminal walls and periodic axes of the update stencils.

    Built from ``resolve_wall_faces`` by each single-device step setup.
    Tangential H is read with an odd image across each magnetic face.
    With ``stencil_order=4`` both curls read the images of a pair of PEC walls.
    """

    pec_faces: frozenset = frozenset()
    pmc_faces: frozenset = frozenset()
    periodic: tuple = (False, False, False)


def h_neighbor(h, axis, *, boundary=None, periodic=(False, False, False),
               index=None, frame=None, owned=None):
    """Backward operand for a tangential-H difference at an E node.

    With N cells, physical H indices are 0..N-1 and the stored high ghost
    is N. PMC requires D_H[0]=2H[0] and D_H[N]=-2H[N-1]. The high operand
    includes H[N] to cancel the stored ghost at consumption. The zero update
    coefficient holds that ghost at zero; no physical H is zeroed.
    Periodic and indexed invariant-axis conventions take precedence.
    ``frame`` bounds this axis's physical rows; ``owned`` selects global faces.
    Neither argument applies to an indexed read.
    """
    if index is not None and (frame is not None or owned is not None):
        raise ValueError("indexed h_neighbor does not accept frame or owned")
    if boundary is not None:
        periodic = boundary.periodic
    n = h.shape[axis]
    from rfx.boundaries.pmc import magnetic_image_faces
    faces = magnetic_image_faces(boundary.pmc_faces, h.shape, periodic) if boundary is not None else frozenset()
    lo = f"{'xyz'[axis]}_lo" in faces
    hi = f"{'xyz'[axis]}_hi" in faces
    if index is None:
        back = jnp.roll(h, 1, axis) if periodic[axis] else _shift_bwd(h, axis)
        edge = [slice(None)] * h.ndim
        lo_owner = True if owned is None else owned.get(f"{'xyz'[axis]}_lo", True)
        hi_owner = True if owned is None else owned.get(f"{'xyz'[axis]}_hi", True)
        if lo and lo_owner is not False:
            edge[axis] = 0 if frame is None else frame[0]
            value = -h[tuple(edge)]
            if lo_owner is not True:
                value = jnp.where(lo_owner, value, back[tuple(edge)])
            back = back.at[tuple(edge)].set(value)
        if hi and hi_owner is not False:
            edge[axis] = -1 if frame is None else frame[1] - 1
            inner = list(edge)
            inner[axis] = -2 if frame is None else frame[1] - 2
            value = h[tuple(edge)] + 2 * h[tuple(inner)]
            if hi_owner is not True:
                value = jnp.where(hi_owner, value, back[tuple(edge)])
            back = back.at[tuple(edge)].set(value)
        return back
    i = int(index[axis])
    if n == 1 or periodic[axis]:
        back = list(index)
        back[axis] = (i - 1) % n
        return h[tuple(back)]
    if i == 0:
        return -h[index] if lo else jnp.zeros_like(h[index])
    back = list(index)
    back[axis] = i - 1
    if hi and i == n - 1:
        return h[index] + 2 * h[tuple(back)]
    return h[tuple(back)]


def _hy_x_difference(hy):
    """Separate the zero extension so Arm CPU vector and scalar Ez loops
    round the same product first. On a slab the leading plane is the halo,
    so the first owned difference still uses the exchanged neighbour.
    """
    return jnp.concatenate((hy[:1], jnp.diff(hy, axis=0)), axis=0)


def curl_h(hx, hy, hz, dx: float | tuple | None, periodic: tuple = (False, False, False),
           stencil_order: int = 2, bloch: tuple | None = None, *,
           boundary=None, scale_after=False, frame=None, owned=None,
           wide_lorentz_drive=False, free=None):
    """The E-update curl of H with per-axis spacing and the realized terminal boundary.

    ``dx`` is one width, a triple of widths or one-dimensional inverse duals
    (:mod:`rfx.stepping.metric`), or ``None`` for coefficients that already
    hold the spacing. ``scale_after`` keeps ADE's subtraction-before-division
    where two axes share one width. H is cast to the caller's compute dtype
    beforehand. ``wide_lorentz_drive`` takes the x difference of Hy through
    :func:`_hy_x_difference` on an Arm CPU, for the graded Lorentz-only update
    with float32 fields and float64 Ez drive coefficients.

    ``free`` holds, for ``stencil_order=4``, the open share of each E edge of a
    model with metal inside the box; see ``_metal4_difference``.
    """
    from rfx.stepping.metric import _same_width, refuse_graded_fourth_order, scaled, uniform_spacing

    refuse_graded_fourth_order(dx, stencil_order)
    if boundary is not None:
        periodic = boundary.periodic
    axes = dx if dx is None or isinstance(dx, tuple) else uniform_spacing(dx).e

    def component(ha, a, hb, b):
        edge = None if free is None else free[3 - a - b]

        def backward(h):
            return _diff_bwd_o(h, a, periodic, stencil_order, bloch, boundary=boundary,
                               frame=None if frame is None else frame.get("xyz"[a]), owned=owned, free=edge)

        if (wide_lorentz_drive and a == 0 and stencil_order == 2 and not periodic[a]
                and not (boundary and boundary.pmc_faces)
                and platform.machine().lower() in ("arm64", "aarch64")):
            da = jax.lax.platform_dependent(ha, cpu=_hy_x_difference, default=backward)
        else:
            da = backward(ha)
        db = _diff_bwd_o(hb, b, periodic, stencil_order, bloch, boundary=boundary,
                         frame=None if frame is None else frame.get("xyz"[b]), owned=owned, free=edge)
        if axes is None:
            return da - db
        if scale_after and _same_width(axes[a], axes[b]):
            return (da - db) / axes[a]
        return scaled(da, a, axes[a]) - scaled(db, b, axes[b])

    return (component(hz, 1, hy, 2), component(hx, 2, hz, 0),
            component(hy, 0, hx, 1))


def _walls_off_periodic(high_wall, periodic):
    """A run-level periodic axis has no wall, even where the grid lists none."""
    return tuple(False if p else w for w, p in zip(high_wall, periodic))


def _material_wall_view(arr, high_wall, *, array_module=jnp):
    """Read the last inside cell at global high walls, without changing cells."""
    for axis, wall in enumerate(high_wall):
        if arr.shape[axis] < 2 or wall is False:
            continue
        indices = array_module.arange(arr.shape[axis])
        indices = array_module.where(wall & (indices == arr.shape[axis] - 1),
                                     indices - 1, indices)
        arr = array_module.take(arr, indices, axis=axis)
    return arr


def _material_bwd_neighbour(arr, ax, periodic, *, high_wall: tuple[bool, bool, bool], array_module=jnp):
    """The cell one step back along ``ax``, with the MATERIAL's outside rule.

    ``jnp.roll(arr, 1, axis=ax)`` on a periodic axis and on a length-1 axis
    (the 2-D lane's self-adjacency) — value for value what
    ``rfx.boundaries.pec._shift(arr, ax, periodic, +1)`` returns there, so the
    edge-average below and the PEC incidence rule wrap the same way (pinned by ``test_edge_averaged_materials``'s
    periodic test).

    Off a periodic axis the two rules differ, and must: ``_shift`` pads with
    ZERO because "no conductor outside the lattice" is the right reading of an
    occupancy, while a permittivity of zero outside the lattice is a division
    by zero and a conductivity of zero is a declaration about a region the
    lattice does not have. The material is edge-replicated instead: the cells
    outside take the boundary cell's own value, so a boundary edge averages
    over the cells that exist.
    """
    arr = _material_wall_view(arr, _walls_off_periodic(high_wall, periodic), array_module=array_module)
    if arr.shape[ax] == 1 or periodic[ax]:
        return array_module.roll(arr, 1, axis=ax)
    first = [slice(None)] * arr.ndim
    first[ax] = slice(0, 1)
    body = [slice(None)] * arr.ndim
    body[ax] = slice(0, arr.shape[ax] - 1)
    return array_module.concatenate([arr[tuple(first)], arr[tuple(body)]], axis=ax)


def edge_averaged_materials(eps_r, sigma, periodic=(False, False, False), *, high_wall: tuple[bool, bool, bool], cell_sizes=None):
    """Per-E-component ``(eps_r, sigma)``: the mean over the edge's four cells.

    THE one spelling of the material-to-edge rule. Every lane that
    turns a cell-centred permittivity or conductivity into an E update
    coefficient goes through here; a hand-copied second rule is this repo's
    recurring defect.

    **The physics.** A Yee E component does not live inside a cell — it lies on
    an edge of the primal lattice, shared by the four cells around it:
    ``Ex(i+½, j, k)`` by cells ``(i, j−1..j, k−1..k)``, ``Ey(i, j+½, k)`` by
    ``(i−1..i, j, k−1..k)``, ``Ez(i, j, k+½)`` by ``(i−1..i, j−1..j, k)``. The
    field on that edge is TANGENTIAL to every interface between those cells, so
    its constitutive parameters are the tangential averages: the four
    conduction paths lie in parallel along the edge, which adds their
    conductances (σ arithmetic), and the tangential component of E is
    continuous across the interface, which makes the effective permittivity the
    arithmetic mean too (the tangential entry of the Kottke/Taflove §10 subcell
    average; the harmonic mean is the NORMAL entry and belongs to a different
    component). Taking the owning cell's value instead puts a conductor's plus
    faces one cell inside the drawn body and makes a dielectric interface
    first-order.

    ``eps_r``, ``sigma`` : cell-centred ``(nx, ny, nz)`` arrays. A conductivity
    that is already per E edge (the design-box tuple) is NOT a cell
    quantity and does not come through here.
    ``periodic`` : per-axis flags; a periodic axis wraps, a non-periodic one
    edge-replicates (see :func:`_material_bwd_neighbour`).

    Returns ``((eps_x, eps_y, eps_z), (sig_x, sig_y, sig_z))``, grid-shaped.

    **Homogeneous regions are bit-identical** to the cell-owned rule: the four
    summands are the same float, and ``((a + a) + (a + a)) * 0.25 == a``
    exactly in binary floating point. That is what keeps every vacuum fixture
    and every uniform-dielectric lock byte-for-byte where it was.
    """
    return (edge_mean_components(eps_r, periodic, high_wall=high_wall, cell_sizes=cell_sizes),
            edge_mean_components(sigma, periodic, high_wall=high_wall, cell_sizes=cell_sizes))


def _edge_mean_four(values):
    """The unchanged equal-transverse-cell arithmetic and operation order."""
    return ((values[0] + values[1]) + (values[2] + values[3])) * 0.25


_EXACT_PARTS = {"float32": ((12,), (12,), "uint32", 32, 24),
                "float64": ((26,), (18, 18), "uint64", 64, 53)}


def _exact_parts(x, leading, word, width, digits, xp):
    """``x`` as a sum of parts with few significant bits each; exact."""
    parts = []
    for keep in leading:
        mask = np.dtype(word).type(((1 << width) - 1) ^ ((1 << (digits - keep)) - 1))
        if xp is np:
            head = (np.ascontiguousarray(x).view(word) & mask).view(x.dtype)
        else:
            head = jax.lax.stop_gradient(jax.lax.bitcast_convert_type(
                jax.lax.bitcast_convert_type(x, word) & mask, x.dtype))
        parts.append(head)
        x = x - head
    return (*parts, x)


def _edge_mean_pair(lo, hi, fraction):
    """One pass of the separable primal-area rule for E materials and poles.

    ``lo + (hi - lo) * fraction``, with the product written as a sum of exact
    part products added in a fixed order. A multiply that feeds an add may be
    fused by the compiler, and the plain form then rounds differently eager,
    under jit and per device (one last bit on a graded mesh). A fused exact
    product rounds the same sum the same way, so this value has one bit
    pattern in every compile context, also when a stamp is added after it.

    That holds for operands that arrive as rounded arrays. A caller that
    forms the cells as a product in the same compiled program (a traced
    ``background + rho * contrast``) can still have THAT multiply fused into
    the subtraction here; non-finite cells and differences below about 1e-28
    (float32) are outside it as well.
    """
    spec = _EXACT_PARTS.get(str(getattr(hi, "dtype", "")))
    if spec is None or not hasattr(fraction, "dtype") or fraction.dtype != hi.dtype:
        return lo + (hi - lo) * fraction
    d_bits, f_bits, word, width, digits = spec
    xp = np if all(isinstance(v, (np.ndarray, np.generic)) for v in (lo, hi, fraction)) else jnp
    if xp is jnp:
        lo, hi, fraction = jnp.broadcast_arrays(jnp.asarray(lo), jnp.asarray(hi), jnp.asarray(fraction))
    else:
        lo, hi, fraction = np.broadcast_arrays(lo, hi, fraction)
    d_parts = _exact_parts(hi - lo, d_bits, word, width, digits, xp)
    f_parts = _exact_parts(fraction, f_bits, word, width, digits, xp)
    result = lo
    for rank in range(len(d_parts) + len(f_parts) - 1):
        for i, d in enumerate(d_parts):
            j = rank - i
            if 0 <= j < len(f_parts):
                result = result + d * f_parts[j]
    return result


class StagedFraction(NamedTuple):
    """The pair mean's width fractions of one slab's rows, divided on the host for the whole axis."""
    rows: Any


def host_width_fractions(d, *, wall, periodic=False, dtype=np.float32):
    """``d / (lo + d)`` along one whole axis of concrete widths, in NumPy.

    A trace around the mean (``jax.checkpoint`` included) turns every jnp value
    into a tracer, so concrete widths stay in NumPy from the first operation.
    """
    d = _material_wall_view(np.asarray(d, dtype=dtype).reshape(-1, 1, 1), (wall, False, False), array_module=np)
    lo = _material_bwd_neighbour(d, 0, (periodic, False, False), high_wall=(False, False, False), array_module=np)
    return _width_fraction(lo, d, np).reshape(-1)


def _width_fraction(lo, d, array_module=jnp):
    """``d / (lo + d)`` for the pair mean, divided on the HOST when the widths
    are concrete.

    A GPU's float division is not correctly rounded, and a compiled program
    folds a division of captured constants on the host: the same widths gave
    one quotient in an eager call on a GPU and another under ``jax.jit``
    (RTX 4070 SUPER: 3 of 9 distinct quotients one bit apart). Concrete widths
    are therefore divided once, in NumPy, wherever the mean is formed. Traced
    widths are divided where they live; a lane that wants the same bits as the
    others keeps its widths concrete.
    """
    if array_module is np or isinstance(lo, jax.core.Tracer) or isinstance(d, jax.core.Tracer):
        return d / (lo + d)
    lo, d = np.asarray(lo), np.asarray(d)
    return jnp.asarray(d / (lo + d))


def _edge_mean_component(arr, t1, t2, periodic, cell_sizes, array_module=jnp, *, high_wall: tuple[bool, bool, bool]):
    high_wall = _walls_off_periodic(high_wall, periodic)
    arr = _material_wall_view(arr, high_wall, array_module=array_module)
    if cell_sizes is not None and any(cell_sizes[t] is not None for t in (t1, t2)):
        result = arr
        for t in (t1, t2):
            d = cell_sizes[t]
            if d is None:
                fraction = 0.5
            elif isinstance(d, StagedFraction):
                fraction = d.rows.reshape([-1 if a == t else 1 for a in range(3)])
            elif not any(isinstance(v, jax.core.Tracer) for v in (d, high_wall[t])):
                fraction = array_module.asarray(host_width_fractions(
                    d, wall=high_wall[t], periodic=periodic[t], dtype=arr.dtype)).reshape(
                        [-1 if a == t else 1 for a in range(3)])
            else:
                shape = [1, 1, 1]
                shape[t] = arr.shape[t]
                d = array_module.asarray(d, dtype=arr.dtype).reshape(shape)
                d = _material_wall_view(d, high_wall, array_module=array_module)
                lo = _material_bwd_neighbour(d, t, periodic, high_wall=high_wall, array_module=array_module)
                fraction = _width_fraction(lo, d, array_module)
            lo = _material_bwd_neighbour(result, t, periodic, high_wall=(False,) * 3, array_module=array_module)
            result = _edge_mean_pair(lo, result, fraction)
        return result
    a1 = _material_bwd_neighbour(arr, t1, periodic, high_wall=(False,) * 3, array_module=array_module)
    a2 = _material_bwd_neighbour(arr, t2, periodic, high_wall=(False,) * 3, array_module=array_module)
    a12 = _material_bwd_neighbour(a1, t2, periodic, high_wall=(False,) * 3, array_module=array_module)
    return _edge_mean_four((arr, a1, a2, a12))


def edge_mean_components(arr, periodic=(False, False, False), *, high_wall: tuple[bool, bool, bool], cell_sizes=None, array_module=jnp):
    """``(mean_x, mean_y, mean_z)``: a cell array averaged over each E edge's
    four incident cells -- the arithmetic of :func:`edge_averaged_materials`,
    which calls it for ``eps_r`` and ``sigma``.

    Also the rule for a dispersive pole: a pole's susceptibility is
    parallel along the edge exactly as a conductivity is, so the edge carries
    ``delta_eps`` times the fraction of its four cells that hold the pole. The
    caller passes the pole's cell mask as a float array and gets that fraction
    back, per component. Equal cells give exact quarters; graded cells use
    the same primal-area fractions as epsilon and sigma. ``cell_sizes`` is
    a tuple of one-dimensional widths, with None for constant axes.
    """
    if array_module is jnp:
        return eager_setup(lambda xp, arr, high_wall, cell_sizes: _edge_means(
            arr, periodic, high_wall, cell_sizes, xp), arr, high_wall, cell_sizes)
    return _edge_means(arr, periodic, high_wall, cell_sizes, array_module)


def _edge_means(arr, periodic, high_wall, cell_sizes, array_module):
    def mean4(c, t1, t2):
        values = arr[c] if isinstance(arr, CellComponents) else arr
        return _edge_mean_component(values, t1, t2, periodic, cell_sizes, array_module, high_wall=high_wall)

    return tuple(mean4(c, *[t for t in range(3) if t != c]) for c in range(3))


def component_e_materials(materials, periodic=(False, False, False), *, high_wall: tuple[bool, bool, bool], cell_sizes=None):
    """Per-component ``(eps_r, sigma)`` of a :class:`MaterialArrays`.

    The volume part is edge-averaged; the lumped stamps
    (``sigma_lumped`` / ``eps_r_lumped``, see :class:`MaterialArrays`) are
    added after the average at their own cell, because a
    lumped device lives on an edge and not in a cell volume -- and only to
    the component whose edge it sits on: a port on Ez loads the Ez
    edge at its node, not the Ex and Ey edges that leave the same node.

    With no stamps this is :func:`edge_averaged_materials` on
    ``materials.eps_r`` and ``materials.sigma`` and nothing else.
    """
    eps_v = electric_cells(materials, "eps_r")
    sig_v = electric_cells(materials, "sigma")
    sig_parts = lumped_components(getattr(materials, "sigma_lumped", None))
    eps_c, sig_c = edge_averaged_materials(
        eps_v, sig_v, periodic, high_wall=high_wall, **({} if cell_sizes is None else dict(cell_sizes=cell_sizes)))
    eps_c = add_lumped_eps(eps_c, getattr(materials, "eps_r_lumped", None))
    sig_c = tuple(s if part is None else s + part
                  for s, part in zip(sig_c, sig_parts))
    from rfx.model.thin_wire import scale_electric
    factors = getattr(materials, "wire_factors", None)
    return scale_electric(eps_c, factors), scale_electric(add_film(sig_c, materials), factors)


_E_COMPONENT_AXIS = {"ex": 0, "ey": 1, "ez": 2}


def cell_component_e_materials(materials, cell, component,
                               periodic=(False, False, False), *, high_wall: tuple[bool, bool, bool], cell_sizes=None, device=None):
    """``(eps_r, sigma)`` the E update uses for ONE component at ONE cell.

    :func:`component_e_materials` restricted to a single node, by indexing the
    four incident cells instead of building grid-sized arrays — what a source
    or port DRIVE coefficient needs, since it is built once per run and may be
    built from traced materials.

    The rule is the same rule: the mean of the VOLUME material over the four
    cells incident to that component's edge, plus the lumped stamps at this
    cell that sit on THIS component's edge. The out-of-domain
    convention is
    :func:`_material_bwd_neighbour`'s — wrap on a periodic or length-1 axis,
    edge-replicate otherwise. ``test_the_cell_helper_agrees_with_the_grid_wide_one``
    pins the two against each other, so this is not a second spelling.

    Why a drive coefficient needs it: ``make_j_source`` turns a current into a
    field increment through the SAME Cb the update multiplies the curl by, and
    a cell-centred Cb on a material step transverse to the injected component
    is off by the ratio of the two permittivities (measured: 0.556x the
    declared current on an eps 1|9 step).

    With device=None placement is unchanged; with a device every gathered cell
    scalar is placed there before any arithmetic.
    """
    axis = _E_COMPONENT_AXIS[str(component).lower()]
    t1, t2 = [a for a in range(3) if a != axis]
    cell = tuple(int(c) for c in cell)
    shape = tuple(materials.eps_r.shape)

    def back(idx, ax):
        if idx > 0:
            return idx - 1
        return shape[ax] - 1 if (periodic[ax] or shape[ax] == 1) else 0

    idxs = []
    for d1 in (0, 1):
        for d2 in (0, 1):
            c = list(cell)
            if d1:
                c[t1] = back(cell[t1], t1)
            if d2:
                c[t2] = back(cell[t2], t2)
            idxs.append(tuple(n - 2 if wall and n > 1 and i == n - 1 else i
                              for i, n, wall in zip(c, shape, high_wall)))

    eps_parts = lumped_components(getattr(materials, "eps_r_lumped", None))
    sig_parts = lumped_components(getattr(materials, "sigma_lumped", None))

    def read(arr, idx):
        value = arr[idx]
        return value if device is None else jax.device_put(value, device)

    def mean4(name, parts):
        cells = electric_cells(materials, name)
        arr = cells[axis] if isinstance(cells, CellComponents) else cells
        v = [read(arr, i) for i in idxs]
        if cell_sizes is not None and any(cell_sizes[t] is not None for t in (t1, t2)):
            fractions = []
            for t in (t1, t2):
                if cell_sizes[t] is None:
                    fractions.append(0.5)
                else:
                    d = jnp.asarray(cell_sizes[t], dtype=arr.dtype)
                    hi = cell[t] - int(high_wall[t] and shape[t] > 1 and cell[t] == shape[t] - 1)
                    fractions.append(_width_fraction(read(d, back(cell[t], t)), read(d, hi)))
            hi = _edge_mean_pair(v[2], v[0], fractions[0])
            lo = _edge_mean_pair(v[3], v[1], fractions[0])
            m = _edge_mean_pair(lo, hi, fractions[1])
        else:
            m = _edge_mean_four((v[0], v[2], v[1], v[3]))
        own = parts[axis]
        return m if own is None else m + read(own, cell)

    film_at = materials._replace(sigma_film=map_lumped(
        materials.sigma_film, lambda part: read(part, cell)))
    sigma = mean4("sigma", sig_parts)
    eps = mean4("eps_r", eps_parts)
    sigma = add_film((sigma,) * 3, film_at)[axis]
    factors = getattr(materials, "wire_factors", None)
    if factors is not None and factors.electric[axis] is not None:
        from rfx.model.thin_wire import wire_storage
        f = read(factors.electric[axis], cell)
        return wire_storage(eps, f), wire_storage(sigma, f)
    return eps, sigma


def cell_component_e_coeffs(materials, cell, component, dt,
                            periodic=(False, False, False), *, high_wall: tuple[bool, bool, bool]):
    """``(Ca, Cb)`` of the E update for one component at one cell."""
    eps_r, sigma = cell_component_e_materials(materials, cell, component,
                                              periodic, high_wall=high_wall)
    return e_update_coeffs(eps_r, sigma, dt)


def e_component_coeffs(materials, dt, periodic=(False, False, False), *, cell_sizes=None, high_wall: tuple[bool, bool, bool]):
    """Per-component E coefficients differentiated through their stored operands."""
    eps, sig = ((materials.components.eps_update, materials.components.sigma_update)
                if materials.components is not None
                else component_e_materials(materials, periodic,
                    **({} if cell_sizes is None else dict(cell_sizes=cell_sizes)), high_wall=high_wall))
    if _realized.ACTIVE is not None:
        eps, sig = _realized.electric(materials, eps, sig, "yee.E", periodic=periodic)
    pairs = [e_update_coeffs(e, s, dt) for e, s in zip(eps, sig)]
    return tuple(p[0] for p in pairs), tuple(p[1] for p in pairs)


def edge_averaged_e_update_coeffs(eps_r, sigma, dt,
                                  periodic=(False, False, False), *, high_wall: tuple[bool, bool, bool]):
    """``((ca_x, ca_y, ca_z), (cb_x, cb_y, cb_z))`` for the edge-averaged rule.

    :func:`edge_averaged_materials` followed by :func:`e_update_coeffs`, which
    stays the single spelling of the coefficient formula itself (the bit-
    identity lock ``tests/locks/test_sheet_refactor_bit_identity.py`` watches
    that function).
    """
    eps, sig = edge_averaged_materials(eps_r, sigma, periodic, high_wall=high_wall)
    pairs = [e_update_coeffs(e, s, dt) for e, s in zip(eps, sig)]
    return tuple(p[0] for p in pairs), tuple(p[1] for p in pairs)


def si_value_eps_r_grad(si_fn, eps_r_fn, *args):
    """``si_fn(*args)``, differentiated as ``eps_r_fn(*args)``.

    The E coefficients are written in SI units, ``eps = eps_r*EPS_0`` and a
    division by it. The VALUE is fine; the REVERSE pass is not. The VJP of
    ``x/eps`` multiplies the cotangent by ``eps**-2`` (about 1.3e22 in vacuum),
    so a float32 cotangent above about 2.6e16 on Cb overflows to inf, and
    ``0*inf`` then gives NaN on the lossless cells. Whether it fires depends
    only on the objective's scale: a sum of squared fields from a
    current-driven graded-mesh run is about 1e17.

    ``eps_r_fn`` computes the same coefficients written in eps_r, with the SI
    constants grouped as Python floats such as ``dt/EPS_0``
    (:func:`e_coeffs_eps_r_units`), so its derivative stays in range. A
    ``jax.custom_jvp`` returns ``si_fn``'s value and takes the tangent from
    ``jax.jvp(eps_r_fn)``. The primal is ``si_fn`` itself, so a run that is
    not differentiated compiles exactly the graph it compiled before. That
    matters because XLA's algebraic simplifier rewrites the SI arithmetic
    so any extra op in the forward graph,
    even one whose value is exactly 0, can move the bits.

    ``args`` are pytrees. Their ``jax.Array`` leaves (concrete or traced) are
    the differentiable inputs, and every other leaf (a Python-float ``dt``, a
    NumPy array) is held fixed. Every array the coefficients depend on must
    therefore be an ARGUMENT: differentiating with respect to a value that
    ``si_fn`` or ``eps_r_fn`` closes over raises ``UnexpectedTracerError``
    (JAX 0.6.2 and 0.10.2). Closing over a traced value that is not
    differentiated works. With no ``jax.Array`` leaf the call is plain host
    arithmetic and returns ``si_fn(*args)``.
    """
    leaves, treedef = jax.tree.flatten(args)
    dyn = [i for i, leaf in enumerate(leaves) if isinstance(leaf, jax.Array)]
    if not dyn:
        return si_fn(*args)

    fixed = [None if isinstance(leaf, jax.Array) else leaf for leaf in leaves]

    def _args(values):
        full = list(fixed)
        for i, v in zip(dyn, values):
            full[i] = v
        return jax.tree.unflatten(treedef, full)

    @jax.custom_jvp
    def _coeffs(*values):
        return si_fn(*_args(values))

    @_coeffs.defjvp
    def _coeffs_jvp(primals, tangents):
        out = _coeffs(*primals)
        _, t_out = jax.jvp(lambda *v: eps_r_fn(*_args(v)), primals, tangents)
        return out, jax.tree.map(lambda t, o: t.astype(o.dtype), t_out, out)

    return _coeffs(*(leaves[i] for i in dyn))


def e_coeffs_eps_r_units(eps_r, sigma, dt, *, inverse=False):
    """``(loss, Cb)`` of the lossy E update written in eps_r units.

    ``k = dt/(2*EPS_0)``, ``loss = sigma*k/eps_r``, ``Cb = (dt/EPS_0) /
    (eps_r + sigma*k)``. These are the SI ``sigma*dt/(2*eps)`` and ``(dt/eps)
    / (1 + loss)`` with ``eps = eps_r*EPS_0`` cancelled, and ``Ca = (1 -
    loss)/(1 + loss)``. When ``dt`` is a number, ``dt/EPS_0`` and ``k`` are
    Python floats, so no SI-sized factor ever meets a cotangent. With
    ``inverse=True`` the first argument is ``1/eps_r`` (the Stage-2 subpixel
    tensor, 0 on a frozen PEC edge): ``loss = sigma*k*inv``, ``Cb =
    (dt/EPS_0)*inv/(1 + loss)``.

    This is the derivative half of :func:`si_value_eps_r_grad` for every
    Ca/Cb builder.
    """
    if not isinstance(dt, jax.Array):
        dt = float(dt)
    k = dt / (2.0 * EPS_0)
    dt_eps0 = dt / EPS_0
    if inverse:
        loss = (sigma * k) * eps_r
        return loss, (dt_eps0 * eps_r) / (1.0 + loss)
    return (sigma * k) / eps_r, dt_eps0 / (eps_r + sigma * k)


def _ca_cb_eps_r_units(eps_r, sigma, dt, inverse=False):
    """``(Ca, Cb)`` from :func:`e_coeffs_eps_r_units`."""
    loss, cb = e_coeffs_eps_r_units(eps_r, sigma, dt, inverse=inverse)
    return (1.0 - loss) / (1.0 + loss), cb


def _e_update_coeffs_si(eps_r, sigma, dt):
    """Divide once so linearization cannot round dt/eps before applying the loss."""
    eps = eps_r * EPS_0
    sigma_dt_2eps = sigma * dt / (2.0 * eps)
    ca = (1.0 - sigma_dt_2eps) / (1.0 + sigma_dt_2eps)
    cb = dt / (eps * (1.0 + sigma_dt_2eps))
    return ca, cb


def e_update_coeffs(eps_r, sigma, dt):
    """``(Ca, Cb)`` of the lossy E update for a permittivity and conductivity.

    Ca = (1 - σ·dt/(2ε)) / (1 + σ·dt/(2ε)),  Cb = dt / (ε (1 + σ·dt/(2ε))).

    This public pair retains Ca/Cb for explicit-coefficient stepping and
    current-source Cb consumers. Canonical Yee stepping forms its private
    a/Cb pair directly from the material loss instead. The arguments here
    are arrays of any shape (or scalars); nothing is grid-sized by construction.

    the values are the SI spelling's bits and the derivative is the
    eps_r spelling's (:func:`si_value_eps_r_grad`). A traced ``eps_r`` or
    ``sigma`` therefore gets a finite gradient at any objective scale.
    """
    return si_value_eps_r_grad(_e_update_coeffs_si, _ca_cb_eps_r_units,
                               eps_r, sigma, dt)



def _nu_e_metric_kwargs(materials, inverse_duals, cell_sizes):
    """Raw NU cells require primal metrics, including an explicit constant axis.

    Rounded inverse duals cannot establish primal-cell constancy. Grid callers
    supply electric_cell_sizes(grid), whose None axes use grid.is_constant.
    """
    if materials.components is not None:
        return {}
    if cell_sizes is not None:
        return dict(cell_sizes=cell_sizes)
    raise ValueError(
        "non-uniform E update requires realized component materials or primal "
        "cell_sizes; unequal or traced dual metrics cannot select the E-edge material rule")



class UpdateCoeffs(NamedTuple):
    """Pre-computed FDTD update coefficients.

    Eliminates per-step coefficient recomputation and optionally bakes in
    PEC boundary enforcement (zero coefficients at boundary cells) to
    remove the need for separate ``apply_pec()`` calls.

    Use :func:`precompute_coeffs` to build.
    The electric curl coefficients include the inverse cell size.
    """
    ch: object
    ca_ex: jnp.ndarray
    ca_ey: jnp.ndarray
    ca_ez: jnp.ndarray
    cb_ex: jnp.ndarray
    cb_ey: jnp.ndarray
    cb_ez: jnp.ndarray


def precompute_coeffs(
    materials: MaterialArrays,
    dt: float,
    dx: float,
    *,
    pec_axes: str = "",
    pec_faces=(),
    periodic: tuple = (False, False, False),
    high_wall: tuple[bool, bool, bool],
) -> UpdateCoeffs:
    """Pre-compute all FDTD update coefficients.

    Parameters
    ----------
    materials : MaterialArrays
    dt, dx : float
    pec_axes : str
        Legacy spelling: axes on which to bake PEC (zero tangential E)
        into the coefficients on BOTH faces.
    pec_faces : iterable of str
        Face labels (``"x_lo"`` ...) to bake, the per-face spelling that
        ``resolve_wall_faces`` produces; a magnetic face is not in
        it. Union with ``pec_axes``. With these baked, ``apply_pec_faces``
        is no longer needed for those faces.
    periodic : tuple of 3 bools
        Passed to :func:`edge_averaged_materials` for the wrap convention of
        the edge average, so the rule has one spelling.

    Returns
    -------
    UpdateCoeffs
    """
    mu = (materials.components.mu_update if materials.components is not None
          else component_h_materials(materials, periodic, high_wall=high_wall))
    if _realized.ACTIVE is not None:
        mu = _realized.magnetic(materials, mu, "precompute.H", periodic=periodic)
    ch = tuple(jnp.float32(dt / (MU_0 * dx)) / m for m in mu)
    if materials.mu_r_wire is not None:
        ch = tuple((dt / (MU_0 * dx)) / m for m in mu)
    elif _realized.ACTIVE is not None:
        ch = tuple(jnp.float32(dt / (MU_0 * dx)) / m for m in mu)

    _eps_c, _sig_c = ((materials.components.eps_update, materials.components.sigma_update) if materials.components is not None
                      else component_e_materials(materials, periodic, high_wall=high_wall))
    if _realized.ACTIVE is not None:
        _eps_c, _sig_c = _realized.electric(
            materials, _eps_c, _sig_c, "precompute.E", periodic=periodic)

    def _bake_si(eps_r_c, sigma_c, dt, dx):
        eps = eps_r_c * jnp.float32(EPS_0)
        loss = sigma_c * jnp.float32(dt) / (jnp.float32(2.0) * eps)
        denom = jnp.float32(1.0) + loss
        return ((jnp.float32(1.0) - loss) / denom,
                (jnp.float32(dt) / eps) / (denom * jnp.float32(dx)))

    def _bake_eps_r(eps_r_c, sigma_c, dt, dx):
        ca, cb = _ca_cb_eps_r_units(eps_r_c, sigma_c, dt)
        return ca, cb / dx

    def _bake(eps_r_c, sigma_c):
        return si_value_eps_r_grad(_bake_si, _bake_eps_r,
                                   eps_r_c, sigma_c, dt, dx)

    (ca_ex, cb_ex) = _bake(_eps_c[0], _sig_c[0])
    (ca_ey, cb_ey) = _bake(_eps_c[1], _sig_c[1])
    (ca_ez, cb_ez) = _bake(_eps_c[2], _sig_c[2])

    faces = set(pec_faces)
    for a in pec_axes:
        faces.update({f"{a}_lo", f"{a}_hi"})
    if faces:
        lo, hi = 0, -1
        if "x_lo" in faces:
            ca_ey = ca_ey.at[lo, :, :].set(0.0)
            ca_ez = ca_ez.at[lo, :, :].set(0.0)
            cb_ey = cb_ey.at[lo, :, :].set(0.0)
            cb_ez = cb_ez.at[lo, :, :].set(0.0)
        if "x_hi" in faces:
            ca_ey = ca_ey.at[hi, :, :].set(0.0)
            ca_ez = ca_ez.at[hi, :, :].set(0.0)
            cb_ey = cb_ey.at[hi, :, :].set(0.0)
            cb_ez = cb_ez.at[hi, :, :].set(0.0)
        if "y_lo" in faces:
            ca_ex = ca_ex.at[:, lo, :].set(0.0)
            ca_ez = ca_ez.at[:, lo, :].set(0.0)
            cb_ex = cb_ex.at[:, lo, :].set(0.0)
            cb_ez = cb_ez.at[:, lo, :].set(0.0)
        if "y_hi" in faces:
            ca_ex = ca_ex.at[:, hi, :].set(0.0)
            ca_ez = ca_ez.at[:, hi, :].set(0.0)
            cb_ex = cb_ex.at[:, hi, :].set(0.0)
            cb_ez = cb_ez.at[:, hi, :].set(0.0)
        if "z_lo" in faces:
            ca_ex = ca_ex.at[:, :, lo].set(0.0)
            ca_ey = ca_ey.at[:, :, lo].set(0.0)
            cb_ex = cb_ex.at[:, :, lo].set(0.0)
            cb_ey = cb_ey.at[:, :, lo].set(0.0)
        if "z_hi" in faces:
            ca_ex = ca_ex.at[:, :, hi].set(0.0)
            ca_ey = ca_ey.at[:, :, hi].set(0.0)
            cb_ex = cb_ex.at[:, :, hi].set(0.0)
            cb_ey = cb_ey.at[:, :, hi].set(0.0)

    return UpdateCoeffs(
        ch=ch,
        ca_ex=ca_ex, ca_ey=ca_ey, ca_ez=ca_ez,
        cb_ex=cb_ex, cb_ey=cb_ey, cb_ez=cb_ez,
    )


def update_he_fast(state: FDTDState, coeffs: UpdateCoeffs, *, boundary=None) -> FDTDState:
    """Combined H + E update using pre-computed :class:`UpdateCoeffs`.

    Performs a full leapfrog step (H half-step then E full-step) with
    PEC baked into the coefficients.  This is the fastest path for the
    common case of non-periodic boundaries with uniform mesh.
    """
    _fdtype = state.ex.dtype
    _cdtype = jnp.promote_types(_fdtype, jnp.float32)
    ex = state.ex.astype(_cdtype)
    ey = state.ey.astype(_cdtype)
    ez = state.ez.astype(_cdtype)
    ch = coeffs.ch
    cx, cy, cz = ch if isinstance(ch, tuple) else (ch,) * 3
    hx = (state.hx.astype(_cdtype) - cx * ((_shift_fwd(ez, 1) - ez) - (_shift_fwd(ey, 2) - ey))).astype(_fdtype)
    hy = (state.hy.astype(_cdtype) - cy * ((_shift_fwd(ex, 2) - ex) - (_shift_fwd(ez, 0) - ez))).astype(_fdtype)
    hz = (state.hz.astype(_cdtype) - cz * ((_shift_fwd(ey, 0) - ey) - (_shift_fwd(ex, 1) - ex))).astype(_fdtype)
    hx_f = hx.astype(_cdtype)
    hy_f = hy.astype(_cdtype)
    hz_f = hz.astype(_cdtype)
    curl_x, curl_y, curl_z = curl_h(
        hx_f, hy_f, hz_f, None, (False, False, False), boundary=boundary)
    ex = (coeffs.ca_ex * ex + coeffs.cb_ex * curl_x).astype(_fdtype)
    ey = (coeffs.ca_ey * ey + coeffs.cb_ey * curl_y).astype(_fdtype)
    ez = (coeffs.ca_ez * ez + coeffs.cb_ez * curl_z).astype(_fdtype)
    return FDTDState(ex=ex, ey=ey, ez=ez, hx=hx, hy=hy, hz=hz,
                     step=state.step + 1)


def _require_nu_aniso_metrics(update):
    """Validate raw-cell metrics before the anisotropic builder is traced."""
    @wraps(update)
    def checked(state, materials, eps_ex, eps_ey, eps_ez, dt,
                inv_dx, inv_dy, inv_dz, *, high_wall, boundary=None, cell_sizes=None):
        metrics = _nu_e_metric_kwargs(materials, (inv_dx, inv_dy, inv_dz), cell_sizes)
        return update(state, materials, eps_ex, eps_ey, eps_ez, dt,
                      inv_dx, inv_dy, inv_dz, high_wall=high_wall, boundary=boundary, **metrics)
    return checked


def _e_update_coeffs_inv_si(inv, sigma, dt):
    """``(Ca, Cb)`` in inverse-eps form, ``inv = 1/eps_r``.

    ``loss = σ · dt · μ / (2 · ε₀)`` is finite for any (σ, μ) ≥ 0, and the
    ``1 + loss`` denominator is ≥ 1, so there is no division hazard.
    """
    inv_eps0 = 1.0 / EPS_0
    loss = 0.5 * sigma * dt * inv * inv_eps0
    ca = (1.0 - loss) / (1.0 + loss)
    cb = (dt * inv * inv_eps0) / (1.0 + loss)
    return ca, cb


def _ca_cb_inv_eps_r_units(inv, sigma, dt):
    return _ca_cb_eps_r_units(inv, sigma, dt, inverse=True)


_LAZY_EXPORTS = {
    "update_e": "rfx.stepping.yee",
    "update_e_aniso": "rfx.stepping.yee",
    "update_e_aniso_inv": "rfx.stepping.yee",
    "update_e_box": "rfx.stepping.yee",
    "update_e_fast": "rfx.stepping.yee",
    "update_e_nu": "rfx.stepping.yee",
    "update_e_nu_aniso": "rfx.stepping.yee",
    "update_h": "rfx.stepping.yee",
    "update_h_fast": "rfx.stepping.yee",
    "update_h_nu": "rfx.stepping.yee",
}


def __getattr__(name):
    from rfx._moved_names import resolve_moved
    return resolve_moved(__name__, _LAZY_EXPORTS, name)
