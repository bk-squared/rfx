"""Near-to-far-field transform for antenna radiation patterns.

Uses the surface equivalence principle: record tangential E and H on a
closed Huygens box during simulation (via running DFT), then compute
far-field radiation integrals.

The DFT accumulation runs inside ``jax.lax.scan`` for efficiency.
Far-field post-processing uses NumPy (runs once after simulation).

References:
    Taflove & Hagness, "Computational Electrodynamics", 3rd ed., Ch. 8
    Balanis, "Advanced Engineering Electromagnetics", Ch. 12

``ETA_0`` is the free-space wave impedance in ohms.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from rfx._internal._precision import HIGHEST
from rfx.core.jax_utils import setup_zeros
from rfx.core.scale import over_power_of_two
from rfx.core.yee import EPS_0, MU_0
from rfx.errors import RfxRefusal
from rfx.grid import C0, Grid
from rfx.measurement._radiated_power import integrate_radiated_power

ETA_0 = float(np.sqrt(MU_0 / EPS_0))
_LINEAR_AXIAL_RATIO_CAP = 1000.0



class NTFFBox(NamedTuple):
    """Near-to-far-field transform surface (Huygens box).

    Grid indices defining a closed rectangular box. Must be inside the
    computational domain and outside any PEC or source regions.

    For the per-face padding fields, ``None`` means unspecified and zero is a physical padding value.

    ``whole_period`` marks the axes on which the box spans a whole period of a
    periodic model (faces at index 0 and n, one plane of the array). ``f_top``
    is the highest of ``freqs`` in Hz, kept outside any trace.
    """
    i_lo: int
    i_hi: int
    j_lo: int
    j_hi: int
    k_lo: int
    k_hi: int
    freqs: jnp.ndarray
    cpml_lo_x: int | None = None
    cpml_hi_x: int | None = None
    cpml_lo_y: int | None = None
    cpml_hi_y: int | None = None
    cpml_lo_z: int | None = None
    cpml_hi_z: int | None = None
    face_centre: bool = False
    w_x_lo: float = 0.5
    w_x_hi: float = 0.5
    w_y_lo: float = 0.5
    w_y_hi: float = 0.5
    w_z_lo: float = 0.5
    w_z_hi: float = 0.5
    witness: object = None
    whole_period: tuple = (False, False, False)
    f_top: float | None = None

    @property
    def collocation(self) -> str:
        """Readable name of the face-cell layout: face_centre or node."""
        return "face_centre" if self.face_centre else "node"

    def spans_period(self, axis, size):
        """A periodic aperture includes the two seam planes at indices 0 and size."""
        bounds = ((self.i_lo, self.i_hi), (self.j_lo, self.j_hi), (self.k_lo, self.k_hi))
        return self.whole_period[axis] and bounds[axis] == (0, size)

    @classmethod
    def from_grid(cls, grid, *, i_lo, i_hi, j_lo, j_hi, k_lo, k_hi, freqs,
                  collocation: str = "face_centre"):
        """Build an NTFFBox with the grid's realized per-face padding.

        Physical zero is the inner edge of each lower-face pad, including
        a zero-cell pad. Symmetric padding keeps the legacy coordinates.

        The box is built for face-centre collocation by default (the
        second-order layout); pass ``collocation="node"`` to reproduce the
        pre-second-order geometry."""
        faces = _ntff_face_pads(grid)
        periodic = getattr(grid, "periodic_axes", "") or ""
        box = cls(
            whole_period=tuple(
                name in periodic and lo == 0 and hi == grid.shape[axis]
                for axis, (name, lo, hi) in enumerate(zip(
                    _AXIS_NAMES, (i_lo, j_lo, k_lo), (i_hi, j_hi, k_hi)))),
            f_top=_highest(freqs),
            i_lo=i_lo, i_hi=i_hi, j_lo=j_lo, j_hi=j_hi, k_lo=k_lo, k_hi=k_hi,
            freqs=freqs,
            cpml_lo_x=int(faces["x_lo"]),
            cpml_hi_x=int(faces["x_hi"]),
            cpml_lo_y=int(faces["y_lo"]),
            cpml_hi_y=int(faces["y_hi"]),
            cpml_lo_z=int(faces["z_lo"]),
            cpml_hi_z=int(faces["z_hi"]),
        )
        if collocation == "face_centre":
            return with_face_centre_collocation(box, grid)
        return box


class _StripAperture(NTFFBox):
    """A prescribed effective height for a z-invariant Method B RCS target."""

    __slots__ = ()

    @staticmethod
    def bounds(nz):
        """The two-cell effective height used by oblique compute_rcs."""
        return nz // 2 - 1, nz // 2 + 1


class NTFFData(NamedTuple):
    """Accumulated DFT of tangential fields on 6 faces.

    x faces store [ey, ez, hy, hz], y faces [ex, ez, hx, hz],
    z faces [ex, ey, hx, hy].  Shape: (n_freqs, face_n1, face_n2, 4).

    Kahan compensation arrays (c_*) maintain near-float64 precision in
    complex64 accumulation over thousands of timesteps. The value read by the
    far-field transform is ``x_lo`` (the compensated running sum); ``c_x_lo``
    is the running Kahan residual carried to the next add, not added at read.
    """
    x_lo: jnp.ndarray
    x_hi: jnp.ndarray
    y_lo: jnp.ndarray
    y_hi: jnp.ndarray
    z_lo: jnp.ndarray
    z_hi: jnp.ndarray
    c_x_lo: jnp.ndarray = None
    c_x_hi: jnp.ndarray = None
    c_y_lo: jnp.ndarray = None
    c_y_hi: jnp.ndarray = None
    c_z_lo: jnp.ndarray = None
    c_z_hi: jnp.ndarray = None

    @property
    def witness_channels(self):
        return None


class _WitnessNTFFData(NamedTuple):
    """The twelve face arrays followed by an admitted projection record."""
    x_lo: jnp.ndarray
    x_hi: jnp.ndarray
    y_lo: jnp.ndarray
    y_hi: jnp.ndarray
    z_lo: jnp.ndarray
    z_hi: jnp.ndarray
    c_x_lo: jnp.ndarray
    c_x_hi: jnp.ndarray
    c_y_lo: jnp.ndarray
    c_y_hi: jnp.ndarray
    c_z_lo: jnp.ndarray
    c_z_hi: jnp.ndarray
    witness_channels: jnp.ndarray


def _ntff_record(channels, **faces):
    if channels is None:
        return NTFFData(**faces)
    return _WitnessNTFFData(**faces, witness_channels=channels)


class ArrayLobes(NamedTuple):
    """Where one cell of an infinite array sends its power, all cells in phase.

    A model with periodic faces is one cell of such an array. The cells add up
    only toward broadside and the grating lobes, so the power of a cell is a sum
    over these directions, not an integral over the sphere.

    E_theta, E_phi : (n_freqs, n_lobes) complex
        Far field of the one cell in each direction, in the units of ``FarFieldResult``.
    direction : (n_freqs, n_lobes, 3)
        Unit vectors.
    solid_angle : (n_freqs, n_lobes) steradians
        ``wavelength**2 / (cell area * cos(angle from the array normal))`` with two
        periodic axes. With one, each lobe is a cone, sampled around the axis:
        ``wavelength / period`` times the step in angle. Zero for an order that
        does not leave the array.
    """
    E_theta: np.ndarray
    E_phi: np.ndarray
    direction: np.ndarray
    solid_angle: np.ndarray

    @property
    def intensity(self):
        """``|E|**2`` of each lobe, zero for an order that does not leave the array."""
        xp = np if isinstance(self.E_theta, np.ndarray) else jnp
        power = xp.abs(self.E_theta) ** 2 + xp.abs(self.E_phi) ** 2
        return xp.where(self.solid_angle > 0, power, 0.0)

    @property
    def power(self):
        """``|E|**2`` summed over the solid angle of the lobes, per frequency."""
        return (self.intensity * self.solid_angle).sum(axis=1)


class FarFieldResult(NamedTuple):
    """Far-field radiation result.

    E_theta, E_phi : (n_freqs, n_theta, n_phi) complex
        Angular far-field components (V·s: the accumulator weights each sample by dt; the 1/r factor is omitted).
    theta : (n_theta,) radians
    phi : (n_phi,) radians
    freqs : (n_freqs,) Hz
    array_lobes : ArrayLobes or None
        In a model with periodic faces, what one cell radiates inside the infinite
        array. ``E_theta`` and ``E_phi`` are then the pattern of that one cell.
    """
    E_theta: np.ndarray
    E_phi: np.ndarray
    theta: np.ndarray
    phi: np.ndarray
    freqs: np.ndarray
    witness: object = None
    array_lobes: ArrayLobes | None = None


def _highest(freqs):
    """The highest frequency as a float, or None where the frequencies are traced."""
    from rfx.core.jax_utils import is_tracer
    if freqs is None or is_tracer(freqs) or not np.size(freqs):
        return None
    if isinstance(freqs, (list, tuple)) and any(map(is_tracer, freqs)):
        return None
    return float(np.max(np.asarray(freqs, dtype=np.float64)))


def _refuse_traced_ntff_grid(grid):
    """Refuse legacy node transforms on a traced graded axis."""
    from rfx._traced_refusal import TracedStructureRefusal
    from rfx.model.graded_grid import NonUniformGrid

    if isinstance(grid, NonUniformGrid) and any(grid.is_traced(a) for a in range(3)):
        raise TracedStructureRefusal(
            "ntff:traced-graded-axis: An NTFF box on a mesh with traced cell widths "
            "requires face-centre collocation on one device without subgridding. "
            "S-parameter gradients on the traced mesh work today; use a concrete "
            "profile for the far field.")


def _cell_widths(grid, axis: int):
    """Per-cell widths along ``axis`` as a NumPy float64 array, or None.

    Returns None when the axis is uniform (a plain ``Grid``), in which case
    the half-cell interpolation weights are 1/2 and nothing has to be read
    off the grid at all. Traced widths retain their tangent; concrete widths
    keep the historical float64 host arithmetic.
    """
    name = ("dx_arr", "dy_arr", "dz")[axis]
    arr = getattr(grid, name, None)
    if arr is None:
        return None
    from rfx.core.jax_utils import is_tracer
    return jnp.asarray(arr) if is_tracer(arr) else np.asarray(arr, dtype=np.float64)


def _normal_weight(widths, idx: int) -> float:
    """Weight on the LOWER-INDEX H sample when interpolating onto node ``idx``.

    The tangential H of a face at node plane ``idx`` is stored at the two
    neighbouring CELL CENTRES, ``idx-1`` (the lower-index side) and ``idx``
    (the higher-index side). The node sits ``d[idx-1]/2`` from the first and
    ``d[idx]/2`` from the second, so the linear weight on the lower-index
    sample is ``d[idx] / (d[idx-1] + d[idx])`` — exactly 1/2 when the two
    cells are the same width.
    """
    if widths is None:
        return 0.5
    if idx < 1 or idx >= len(widths):
        return 0.5
    from rfx.core.jax_utils import is_tracer
    if is_tracer(widths):
        d_lo, d_hi = widths[idx - 1], widths[idx]
        return jnp.where(d_lo + d_hi > 0, d_hi / (d_lo + d_hi), 0.5)
    d_lo = float(widths[idx - 1])
    d_hi = float(widths[idx])
    total = d_lo + d_hi
    if total <= 0.0:
        return 0.5
    return d_hi / total


_AXIS_NAMES = ("x", "y", "z")


def _ntff_face_pads(grid, box: NTFFBox | None = None):
    """Resolve NTFF padding from the realized grid, preserving zero.

    Explicit box metadata must agree with that grid; silently accepting a
    box from a different grid changes the complex phase. Hand-built boxes
    may omit the metadata. Only legacy grid-like objects without realized
    pad attributes use box metadata, face_layers or the scalar budget.
    Both Grid and NonUniformGrid always take the realized-pad branch.
    """
    pads = {}
    for axis in _AXIS_NAMES:
        for side in ("lo", "hi"):
            face = f"{axis}_{side}"
            field = f"cpml_{side}_{axis}"
            explicit = getattr(box, field, None)
            realized = getattr(grid, f"pad_{face}", None)
            if realized is not None:
                if explicit is not None and explicit != realized:
                    raise ValueError(
                        f"NTFF box {field}={explicit} does not match the grid's "
                        f"realized pad_{face}={realized}; use NTFFBox.from_grid "
                        "with the grid used for accumulation, or leave pad "
                        "metadata unspecified (None).")
                pads[face] = int(realized)
            elif explicit is not None:
                pads[face] = int(explicit)
            else:
                faces = getattr(grid, "face_layers", None) or {}
                legacy = getattr(grid, "cpml_layers", 0)
                pads[face] = int(faces.get(face, 0 if legacy is None else legacy))
    return pads


def _grid_axis_counts(grid):
    """(nx, ny, nz) off a grid object, or None when it does not say."""
    shape = getattr(grid, "shape", None)
    if shape is not None and len(shape) == 3:
        return tuple(int(v) for v in shape)
    n = [getattr(grid, name, None) for name in ("nx", "ny", "nz")]
    if all(v is not None for v in n):
        return tuple(int(v) for v in n)
    return None


def _axis_node_positions(grid, axis: int, cpml_lo: int, n: int):
    """Node coordinates on ``axis`` in metres, in the transform's own frame.

    Physical zero sits at the inner edge of the lo-face CPML, the same
    convention ``_face_positions`` uses, so these are the numbers a caller
    passed to ``corner_lo`` / ``corner_hi``.
    """
    widths = _cell_widths(grid, axis)
    if widths is not None:
        from rfx.core.jax_utils import is_tracer
        if is_tracer(widths):
            from rfx.model.graded_admission import nominal_cells
            widths = nominal_cells(grid, axis, padded=True)
        edges = np.concatenate([[0.0], np.cumsum(widths)])
        return edges[:n + 1] - edges[min(cpml_lo, len(edges) - 1)]
    dx = float(getattr(grid, "dx", 0.0) or 0.0)
    d = float(getattr(grid, "dy", dx)) if axis == 1 else dx
    return (np.arange(n + 1, dtype=np.float64) - cpml_lo) * d


def _face_centre_margin_failures(box: NTFFBox, counts):
    """Axes whose faces have no room for the half-cell averages.

    Returns a list of ``(axis_index, lo, hi, n)``.
    """
    bounds = ((box.i_lo, box.i_hi), (box.j_lo, box.j_hi), (box.k_lo, box.k_hi))
    bad = []
    for axis, ((lo, hi), n) in enumerate(zip(bounds, counts)):
        if box.spans_period(axis, n):
            continue
        if lo < 1 or hi > n - 1 or hi <= lo:
            bad.append((axis, int(lo), int(hi), int(n)))
    return bad


def _raise_face_centre_margin(box: NTFFBox, counts, grid=None):
    """Refuse a box with no room, naming the axis in cells and in metres."""
    bad = _face_centre_margin_failures(box, counts)
    if not bad:
        return
    lines = []
    flat = False
    for axis, lo, hi, n in bad:
        name = _AXIS_NAMES[axis]
        if n < 3:
            flat = True
            lines.append(
                f"  {name}: the grid is {n} cell(s) deep, so no box can have "
                f"a cell on both sides of both {name} faces")
            continue
        detail = f"  {name}: faces at index {lo} and {hi} of {n} cells"
        pad_lo = getattr(grid, f"pad_{name}_lo", None)
        if pad_lo is not None and 0 <= lo <= n and 0 <= hi <= n:
            pos = _axis_node_positions(grid, axis, pad_lo, n)
            detail += (
                f" ({pos[lo]:.6g} m and {pos[hi]:.6g} m); this axis can carry "
                f"a face anywhere in [{pos[1]:.6g} m, {pos[n - 1]:.6g} m]")
        lines.append(detail)
    remedy = (
        "the far-field transform needs a 3-D box: give every axis at least "
        "three cells" if flat else
        "move each face at least one cell further inside the domain")
    raise ValueError(
        "NTFF box has no room for the face-centre half-cell averages. "
        "Moving a face sample to the centre of its cell reads one index "
        "further out than the face itself, so every face must sit at least "
        "one cell inside the array bounds (1 <= lo < hi <= n-1).\n"
        + "\n".join(lines)
        + f"\nRemedy: {remedy}. The corners come from "
          "Simulation.add_ntff_box(corner_lo=..., corner_hi=...) "
          "(rfx.farfield.make_ntff_box)."
    )


def with_face_centre_collocation(box: NTFFBox, grid) -> NTFFBox:
    """Return ``box`` set up to accumulate at the centre of each face cell.

    Fills in ``face_centre=True`` and the six half-cell
    interpolation weights read off this grid's cell widths. Any grid whose
    axes are uniform gets 1/2 on every face.

    Refuses here, where the grid is still in hand and the offending face can
    be named in metres, rather than leaving it to the index-only backstop in
    ``accumulate_ntff``.
    """
    counts = _grid_axis_counts(grid)
    if counts is not None:
        _raise_face_centre_margin(box, counts, grid)
    weights: dict = {}
    for axis, faces in enumerate(((box.i_lo, box.i_hi), (box.j_lo, box.j_hi), (box.k_lo, box.k_hi))):
        widths = _cell_widths(grid, axis)
        if box.whole_period[axis] and widths is not None:
            seam = jnp.asarray(widths)[jnp.array([-1, 0])] if not isinstance(widths, np.ndarray) else widths[[-1, 0]]
            widths, faces = seam, (1, 1)
        for side, face in zip(("lo", "hi"), faces):
            weights[f"w_{_AXIS_NAMES[axis]}_{side}"] = _normal_weight(widths, face)
    return box._replace(face_centre=True, **weights)


def make_ntff_box(
    grid: Grid,
    corner_lo: tuple[float, float, float],
    corner_hi: tuple[float, float, float],
    freqs: ArrayLike,
    *,
    collocation: str = "face_centre",
) -> NTFFBox:
    """Create an NTFF box from physical coordinates.

    The box is built for face-centre collocation (the second-order layout);
    pass ``collocation="node"`` for the pre-second-order geometry.

    On a periodic axis the box lies inside the cell, a cell or more from both
    ends, or spans the whole period from 0 to its end.
    """
    from rfx._internal._periodic import interval_indices
    lo, hi = interval_indices(grid, corner_lo, corner_hi)
    for a in range(3):
        if hi[a] == grid.shape[a] and lo[a] != 0:
            raise ValueError(
                f"NTFF box: the high {_AXIS_NAMES[a]} face lies on the end of the period and the low "
                "face does not lie on its start. Span the whole period (corner 0 to its end), or "
                "move the high face inside the period.")
    f_top = _highest(freqs)
    return NTFFBox.from_grid(
        grid,
        i_lo=lo[0], i_hi=hi[0],
        j_lo=lo[1], j_hi=hi[1],
        k_lo=lo[2], k_hi=hi[2],
        freqs=jnp.asarray(freqs, dtype=jnp.float32),
        collocation=collocation,
    )._replace(f_top=f_top)


def ntff_accum_dtype(field_dtype=jnp.float32):
    """Complex dtype for the NTFF DFT scan carry, given the field dtype.

    One policy, shared by ``init_ntff_data`` (allocation) and
    ``accumulate_ntff`` (the scan body), so the ``lax.scan`` carry closes:
    the accumulator is the complex type matching
    ``promote_types(field_dtype, float32)``.

    * float16 (``precision="mixed"``) -> complex64.  The float32 floor is
      mandatory: this is a recursive accumulator and must never land in
      float16, whose 11-bit mantissa would destroy the running DFT.
    * float32 (the default)           -> complex64.  Unchanged, x64 or not.
    * float64 (``precision="float64"``) -> complex128.
    * complex64 (the oblique-Bloch path) -> complex64.  A flat float32
      pin would break that path; ``promote_types`` preserves complex.
    """
    return jnp.result_type(
        jnp.promote_types(jnp.dtype(field_dtype), jnp.float32), jnp.complex64)


def init_ntff_data(box: NTFFBox, *, field_dtype=jnp.float32) -> NTFFData | _WitnessNTFFData:
    """Initialize zeroed NTFF DFT accumulators.

    Uses Kahan compensated summation (the ``c_*`` arrays), which keeps
    near-float64 precision in complex64 over thousands of timesteps. Plain
    float32 accumulation would lose the signal at coarse dx, where the
    per-step phase rotation is small; Kahan avoids that. That design is
    unchanged — at the default float32 field storage the accumulator is
    complex64 whether or not JAX x64 mode is on.

    Dtype note
    -----------------------
    Pinning the accumulator to ``complex64`` raises an MLIR scan-carry mismatch under x64. ``dt`` reaches
    ``accumulate_ntff`` as a **numpy float64 scalar** (``grid.dt``), and numpy
    scalars are strongly typed in JAX, so under x64 the phase factor — and
    therefore the scan body's output — is complex128 while the carry was
    allocated complex64. The fields are NOT the promoting quantity; they stay
    float32. So the accumulator follows ``ntff_accum_dtype`` and
    ``accumulate_ntff`` pins its phase arithmetic to that same dtype.
    """
    _cdtype = ntff_accum_dtype(field_dtype)
    nf = len(box.freqs)
    ni = box.i_hi - box.i_lo
    nj = box.j_hi - box.j_lo
    nk = box.k_hi - box.k_lo
    def _z(shape):
        return setup_zeros(shape, _cdtype)
    from rfx.measurement.ntff_witness import allocate_projection
    channels = None if box.witness is None else allocate_projection(box.witness, _cdtype)
    return _ntff_record(channels,
        x_lo=_z((nf, nj, nk, 4)), x_hi=_z((nf, nj, nk, 4)),
        y_lo=_z((nf, ni, nk, 4)), y_hi=_z((nf, ni, nk, 4)),
        z_lo=_z((nf, ni, nj, 4)), z_hi=_z((nf, ni, nj, 4)),
        c_x_lo=_z((nf, nj, nk, 4)), c_x_hi=_z((nf, nj, nk, 4)),
        c_y_lo=_z((nf, ni, nk, 4)), c_y_hi=_z((nf, ni, nk, 4)),
        c_z_lo=_z((nf, ni, nj, 4)), c_z_hi=_z((nf, ni, nj, 4)),
    )



def _require_face_centre_margin(box: NTFFBox, shape) -> None:
    """Refuse a box that has no room for the half-cell averages.

    Moving a face sample to the centre of its face cell reads one index
    further out than the face itself: the tangential H needs the cell on the
    LOWER-INDEX side of every face (``lo-1`` at the low face) and the
    in-plane averages need the node one past the high face (``hi``, and
    ``hi+1`` never — the half-open range stops at ``hi``). So every box face
    must be at least one cell away from the array boundary. Nothing upstream
    guarantees it (``make_ntff_box`` just rounds the requested corners), so
    this is the backstop — the one point all three runners pass through.
    ``with_face_centre_collocation`` refuses earlier, with the grid still in
    hand, so a user gets the offending face in metres.
    """
    counts = (int(shape[0]), int(shape[1]), int(shape[2]))
    _raise_face_centre_margin(box, counts, grid=None)



_AXIS_FACE_ATTRS = {"x": ("i_lo", "i_hi"), "y": ("j_lo", "j_hi"),
                    "z": ("k_lo", "k_hi")}
_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


class NTFFBoxPlacementError(RfxRefusal):
    """A box face parallel to a TFSF injection plane reads injected field.

    Carries the offending face and the nearest index that satisfies the
    invariant, so a caller can act on it without parsing the message.
    """

    def __init__(self, message, *, axis, face, index, required_index,
                 plane_lo, plane_hi):
        super().__init__(message)
        self.axis = axis
        self.face = face
        self.index = index
        self.required_index = required_index
        self.plane_lo = plane_lo
        self.plane_hi = plane_hi


def _face_sample_offsets(box: NTFFBox) -> tuple[int, int]:
    """Lowest and highest offset, relative to the face node, that a box face
    reads out of the state arrays along its own normal.

    ``face_centre`` interpolates the tangential H across the face from the two
    half-cell planes that straddle it — the one at ``idx-1`` and the one at
    ``idx`` — while E stays on the face node ``idx``: offsets -1 and 0. The
    legacy ``node`` layout takes E and H both at ``idx``: offset 0 only. All
    three of ``_x_face`` / ``_y_face`` / ``_z_face`` in ``accumulate_ntff``
    use the same pair, so one rule covers every axis.
    """
    if bool(getattr(box, "face_centre", False)):
        return -1, 0
    return 0, 0


def _sample_names(off: int, idx: int) -> tuple:
    """The stored samples a face at ``idx`` reads at offset ``off``."""
    if off == 0:
        return (f"E[{idx}]", f"H[{idx}]")
    return (f"H[{idx + off}]",)


def _listed(names) -> str:
    """``a``, ``a and b``, ``a, b and c`` — with the matching verb."""
    names = list(names)
    verb = " is" if len(names) == 1 else " are"
    if len(names) == 1:
        return names[0] + verb
    return ", ".join(names[:-1]) + " and " + names[-1] + verb


def require_box_encloses_injected_region(
    box: NTFFBox,
    planes: dict[str, tuple[int, int]],
    *,
    context: str | None = None,
    shape=None,
) -> None:
    """Refuse a Huygens box that does not enclose the injected region.

    INVARIANT: every sample that a box face PARALLEL to an injection plane
    reads lies in the scattered-field region.

    A total-field/scattered-field source injects a plane wave between two
    node planes on each axis it drives (``planes`` maps that axis to the
    pair). Between them the grid carries incident + scattered field; outside,
    scattered only. The far-field integral is a surface integral of the
    SCATTERED field, and it is only that when the box surrounds the whole
    injected region: then the incident wave enters and leaves through the
    box and cancels in the sum. Two ways to break it, both silent:

    * a face that reads samples from both regions — the full incident H
      lands on a face that should carry scattered field only;
    * a face wholly inside the injected region while the opposite face is
      outside it — no single face mixes, but the incident wave no longer
      cancels around the box.

    Measured on an 18 mm eps_r=4 cube at 9/10/11 GHz, against a clean box
    (1.2049e-03 m^2 band backscatter): the mixed high face gives
    1.4405e-01 m^2 (+20.8 dB), and the split box (low face one cell inside
    the low plane, high face correctly outside) 4.9577e-03 m^2 (+6.1 dB).
    A box wholly inside the injected region reports 1.94e-03 m^2 of
    backscatter from an EMPTY domain, so it measures the source, not a
    scatterer.

    Which samples a face reads depends on its collocation, so the required
    indices are derived from ``box.face_centre`` rather than written down as
    a number of cells. The node layout is NOT exempt: the split box under
    ``collocation="node"`` measures +16.2 dB.

    Axes the source does not inject on are not checked. rfx's normal-
    incidence source is two x planes and its slab is infinite in y and z, so
    every closed box crosses it there; that is a different matter, handled by
    ``compute_rcs(..., subtract_incident_reference=True)``.

    ``context`` is appended verbatim — a caller that owns the levers (domain
    size, margins, offsets) uses it to say which of them to move. ``shape``
    lets the message say the domain is too small instead of naming an index
    the array cannot hold.

    Raises :class:`NTFFBoxPlacementError` (a ``ValueError``). Runs on Python
    ints at trace time — no JAX arrays, so it is safe to call from a runner
    before the scan is built.
    """
    if not planes:
        return
    lo_off, hi_off = _face_sample_offsets(box)
    for axis in ("x", "y", "z"):
        if axis not in planes:
            continue
        p_lo, p_hi = (int(v) for v in planes[axis])
        lo_attr, hi_attr = _AXIS_FACE_ATTRS[axis]
        lo, hi = int(getattr(box, lo_attr)), int(getattr(box, hi_attr))
        lo_required = p_lo - 1 - hi_off
        hi_required = p_hi + 1 - lo_off
        if lo > lo_required:
            _raise_face_inside_injected_region(
                box, axis, lo_attr, lo, lo_required, p_lo, p_hi,
                lo_off, hi_off, context, shape)
        if hi < hi_required:
            _raise_face_inside_injected_region(
                box, axis, hi_attr, hi, hi_required, p_lo, p_hi,
                lo_off, hi_off, context, shape)


def _raise_face_inside_injected_region(box, axis, face, idx, required,
                                       p_lo, p_hi, lo_off, hi_off,
                                       context, shape):
    """Name the face, the samples that are not scattered, and where to move."""
    offsets = list(range(lo_off, hi_off + 1))
    reads = ", ".join(n for off in offsets for n in _sample_names(off, idx))
    inside = [n for off in offsets if p_lo <= idx + off <= p_hi
              for n in _sample_names(off, idx)]
    if inside:
        where = f"{_listed(inside)} inside the injected region"
    else:
        side = "below" if idx < p_lo else "above"
        where = (f"all of them lie {side} the injected region, on the wrong "
                 "side of it, so the box does not enclose it")
    direction = ">=" if required > idx else "<="
    remedy = f"move {face} from {idx} to {direction} {required}"
    if shape is not None:
        n = int(shape[_AXIS_INDEX[axis]])
        if not (1 <= required <= n - 1):
            remedy = (
                f"no {face} works on this grid: the box would have to reach "
                f"index {required}, and the {axis} axis is {n} cells with "
                f"faces limited to [1, {n - 1}]. Enlarge the domain along "
                f"{axis}, or move the injection planes inward"
            )
    message = (
        f"NTFF box {axis} face {face}={idx} does not clear the TFSF "
        f"injection planes. The wave is injected between {axis} index "
        f"{p_lo} and {p_hi}: E and H stored at index i carry incident + "
        f"scattered there and scattered only outside. A Huygens box has to "
        f"enclose the whole injected region — otherwise the incident wave "
        f"does not cancel around the box — so every sample a face parallel "
        f"to an injection plane reads must be scattered-field. With "
        f"{box.collocation} collocation this face reads {reads}; "
        f"{where}.\n"
        "Invariant: every sample a box face parallel to an injection plane "
        "reads lies in the scattered-field region.\n"
        f"Remedy: {remedy}."
    )
    if context:
        message += f"\n{context}"
    raise NTFFBoxPlacementError(
        message, axis=axis, face=face, index=idx, required_index=required,
        plane_lo=p_lo, plane_hi=p_hi)


def accumulate_ntff(
    ntff_data: NTFFData | _WitnessNTFFData,
    state,
    box: NTFFBox,
    dt: float,
    step_idx,
    *,
    x_offset: int = 0,
    owned_x: tuple[int, int] | None = None,
    owned_x_faces: tuple[bool, bool] = (True, True),
) -> NTFFData | _WitnessNTFFData:
    """Accumulate one timestep of tangential field DFTs on all 6 faces.

    Called from the scan body.  ``step_idx`` comes from the scan xs.
    Slab callers may select a global half-open ``owned_x`` range for y/z
    faces and ``owned_x_faces`` for the two x planes. ``x_offset`` maps
    global x indices to the local array (including ghosts). They validate
    the global sampling margin before partitioning; absent x faces have
    zero-sized arrays. The stencil, phases and Kahan operations are shared.

    On a Yee lattice the four tangential components of a face do not sit on
    top of each other: the two E components straddle the face cell along
    different in-plane edges, and the two H components sit half a cell OFF
    the face along its normal. With ``box.collocation == "face_centre"``
    each one is moved to the centre of its face cell before it enters the
    running DFT — an exact midpoint average between two nodes in the plane,
    and a linear interpolation across the face along the normal — so the
    surface integral downstream is a midpoint rule and the transform is
    second order in the cell size. ``"node"`` keeps the legacy layout: every
    component taken where the lattice stores it and treated as if it sat at
    the cell's lower-corner node.

    Time stamps: the runners call this after the E update, so the state
    holds E at ``(n+1)*dt`` and H at ``(n+1/2)*dt``. Each field is stamped
    with its own sample time, which makes the half-step register between
    them exact. (Before this was fixed E was stamped at ``n*dt`` — a full
    step early, so E ran half a step BEHIND H instead of half a step ahead.)
    """
    weights = None
    channels = ntff_data.witness_channels
    if box.witness is not None:
        weights = getattr(box.witness, "weights", ())
        if channels is None or len(weights) != 6:
            raise RfxRefusal('ntff:witness-unprepared: initialize the admitted projection record before stepping')
    faces, samples = _ntff_step(ntff_data, state, box, dt, step_idx, x_offset=x_offset,
                              owned_x=owned_x, owned_x_faces=owned_x_faces)
    if weights is None:
        return faces
    from rfx.measurement.ntff_witness import project_face
    value = sum(project_face(w, x) for w, x in zip(weights, samples, strict=True))
    return _ntff_record(channels.at[step_idx].set(value), **faces._asdict())


def _ntff_step(ntff_data, state, box, dt, step_idx, *, x_offset, owned_x, owned_x_faces):
    """Sample each owned face once for its DFT and optional instantaneous projection."""
    _cdtype = ntff_data.x_lo.dtype
    from rfx.measurement.dft import phase
    phase_e = phase(step_idx, box.freqs, dt, 'E', dtype=_cdtype)
    phase_h = phase(step_idx, box.freqs, dt, 'H', dtype=_cdtype)
    ph = jnp.stack([phase_e, phase_e, phase_h, phase_h], axis=-1)
    ph = ph[:, None, None, :]

    i0, i1 = (box.i_lo, box.i_hi) if owned_x is None else owned_x
    i0, i1 = i0 - x_offset, i1 - x_offset
    j0, j1 = box.j_lo, box.j_hi
    k0, k1 = box.k_lo, box.k_hi
    face_centre = bool(getattr(box, "face_centre", False))
    if face_centre and owned_x is None:
        _require_face_centre_margin(box, state.ex.shape)

    def _ahead(field, index, axis):
        """The samples of ``field[index]`` one cell further along ``axis``; a whole period ends at its start."""
        if box.whole_period[axis]:
            plane = sum(isinstance(s, slice) for s in index[:axis])
            return jnp.roll(field[index], -1, axis=plane)
        moved = slice(index[axis].start + 1, index[axis].stop + 1)
        return field[index[:axis] + (moved,) + index[axis + 1:]]

    def _x_face(idx, w_lo):
        if not face_centre:
            return jnp.stack([
                state.ey[idx, j0:j1, k0:k1],
                state.ez[idx, j0:j1, k0:k1],
                state.hy[idx, j0:j1, k0:k1],
                state.hz[idx, j0:j1, k0:k1],
            ], axis=-1)
        below = idx - 1
        at, under = np.s_[idx, j0:j1, k0:k1], np.s_[below, j0:j1, k0:k1]
        ey = 0.5 * (state.ey[at] + _ahead(state.ey, at, 2))
        ez = 0.5 * (state.ez[at] + _ahead(state.ez, at, 1))
        hy_lo = 0.5 * (state.hy[under] + _ahead(state.hy, under, 1))
        hy_hi = 0.5 * (state.hy[at] + _ahead(state.hy, at, 1))
        hz_lo = 0.5 * (state.hz[under] + _ahead(state.hz, under, 2))
        hz_hi = 0.5 * (state.hz[at] + _ahead(state.hz, at, 2))
        return jnp.stack([
            ey, ez,
            w_lo * hy_lo + (1.0 - w_lo) * hy_hi,
            w_lo * hz_lo + (1.0 - w_lo) * hz_hi,
        ], axis=-1)

    def _y_face(idx, w_lo):
        if not face_centre:
            return jnp.stack([
                state.ex[i0:i1, idx, k0:k1],
                state.ez[i0:i1, idx, k0:k1],
                state.hx[i0:i1, idx, k0:k1],
                state.hz[i0:i1, idx, k0:k1],
            ], axis=-1)
        below = idx - 1
        at, under = np.s_[i0:i1, idx, k0:k1], np.s_[i0:i1, below, k0:k1]
        ex = 0.5 * (state.ex[at] + _ahead(state.ex, at, 2))
        ez = 0.5 * (state.ez[at] + _ahead(state.ez, at, 0))
        hx_lo = 0.5 * (state.hx[under] + _ahead(state.hx, under, 0))
        hx_hi = 0.5 * (state.hx[at] + _ahead(state.hx, at, 0))
        hz_lo = 0.5 * (state.hz[under] + _ahead(state.hz, under, 2))
        hz_hi = 0.5 * (state.hz[at] + _ahead(state.hz, at, 2))
        return jnp.stack([
            ex, ez,
            w_lo * hx_lo + (1.0 - w_lo) * hx_hi,
            w_lo * hz_lo + (1.0 - w_lo) * hz_hi,
        ], axis=-1)

    def _z_face(idx, w_lo):
        if not face_centre:
            return jnp.stack([
                state.ex[i0:i1, j0:j1, idx],
                state.ey[i0:i1, j0:j1, idx],
                state.hx[i0:i1, j0:j1, idx],
                state.hy[i0:i1, j0:j1, idx],
            ], axis=-1)
        below = idx - 1
        at, under = np.s_[i0:i1, j0:j1, idx], np.s_[i0:i1, j0:j1, below]
        ex = 0.5 * (state.ex[at] + _ahead(state.ex, at, 1))
        ey = 0.5 * (state.ey[at] + _ahead(state.ey, at, 0))
        hx_lo = 0.5 * (state.hx[under] + _ahead(state.hx, under, 0))
        hx_hi = 0.5 * (state.hx[at] + _ahead(state.hx, at, 0))
        hy_lo = 0.5 * (state.hy[under] + _ahead(state.hy, under, 1))
        hy_hi = 0.5 * (state.hy[at] + _ahead(state.hy, at, 1))
        return jnp.stack([
            ex, ey,
            w_lo * hx_lo + (1.0 - w_lo) * hx_hi,
            w_lo * hy_lo + (1.0 - w_lo) * hy_hi,
        ], axis=-1)

    def _kahan_add(s, c, val):
        """Kahan step: (sum, comp, value) -> (new_sum, new_comp)"""
        y = val - c
        t = s + y
        new_c = (t - s) - y
        return t, new_c

    x_top, y_top, z_top = (lo if whole else hi for whole, lo, hi in zip(
        box.whole_period, (box.i_lo, j0, k0), (box.i_hi, j1, k1)))
    empty = jnp.zeros((0, k1 - k0, 4), dtype=state.ey.dtype)
    samples = (
        _x_face(box.i_lo - x_offset, box.w_x_lo) if owned_x_faces[0] else empty,
        _x_face(x_top - x_offset, box.w_x_hi) if owned_x_faces[1] else empty,
        _y_face(j0, box.w_y_lo), _y_face(y_top, box.w_y_hi),
        _z_face(k0, box.w_z_lo), _z_face(z_top, box.w_z_hi))
    xl_val, xh_val, yl_val, yh_val, zl_val, zh_val = (ph * x[None] for x in samples)
    c_xl = ntff_data.c_x_lo if ntff_data.c_x_lo is not None else jnp.zeros_like(ntff_data.x_lo)
    c_xh = ntff_data.c_x_hi if ntff_data.c_x_hi is not None else jnp.zeros_like(ntff_data.x_hi)
    c_yl = ntff_data.c_y_lo if ntff_data.c_y_lo is not None else jnp.zeros_like(ntff_data.y_lo)
    c_yh = ntff_data.c_y_hi if ntff_data.c_y_hi is not None else jnp.zeros_like(ntff_data.y_hi)
    c_zl = ntff_data.c_z_lo if ntff_data.c_z_lo is not None else jnp.zeros_like(ntff_data.z_lo)
    c_zh = ntff_data.c_z_hi if ntff_data.c_z_hi is not None else jnp.zeros_like(ntff_data.z_hi)

    new_xl, new_c_xl = _kahan_add(ntff_data.x_lo, c_xl, xl_val)
    new_xh, new_c_xh = _kahan_add(ntff_data.x_hi, c_xh, xh_val)
    new_yl, new_c_yl = _kahan_add(ntff_data.y_lo, c_yl, yl_val)
    new_yh, new_c_yh = _kahan_add(ntff_data.y_hi, c_yh, yh_val)
    new_zl, new_c_zl = _kahan_add(ntff_data.z_lo, c_zl, zl_val)
    new_zh, new_c_zh = _kahan_add(ntff_data.z_hi, c_zh, zh_val)

    return NTFFData(
        x_lo=new_xl, x_hi=new_xh,
        y_lo=new_yl, y_hi=new_yh,
        z_lo=new_zl, z_hi=new_zh,
        c_x_lo=new_c_xl, c_x_hi=new_c_xh,
        c_y_lo=new_c_yl, c_y_hi=new_c_yh,
        c_z_lo=new_c_zl, c_z_hi=new_c_zh,
    ), samples



def _surface_currents(fields, axis, sign):
    """Compute J_s = n x H, M_s = -n x E from stored tangential DFTs.

    Parameters
    ----------
    fields : (..., 4) complex — stored tangential components
    axis : 0, 1, 2 — face normal axis
    sign : +1 (hi face) or -1 (lo face)

    Returns (J, M) each (..., 3) in (x, y, z) order.
    """
    s = sign
    f0, f1, f2, f3 = (fields[..., i] for i in range(4))
    z = np.zeros_like(f0)

    if axis == 0:
        J = np.stack([z, -s * f3, s * f2], axis=-1)
        M = np.stack([z, s * f1, -s * f0], axis=-1)
    elif axis == 1:
        J = np.stack([s * f3, z, -s * f2], axis=-1)
        M = np.stack([-s * f1, z, s * f0], axis=-1)
    else:
        J = np.stack([-s * f3, s * f2, z], axis=-1)
        M = np.stack([s * f1, -s * f0, z], axis=-1)

    return J, M




def _face_positions(axis, idx, other_ranges, dx, cpml_lo_x, cpml_lo_y, cpml_lo_z,
                    dy=None, z_edges=None, x_edges=None, y_edges=None,
                    centre=False):
    """Build (n1, n2, 3) position array for a face.

    Parameters
    ----------
    cpml_lo_x, cpml_lo_y, cpml_lo_z : int
        Per-axis low-face CPML thicknesses; used as the physical-origin
        offset on each axis so that physical coord 0 sits at the inner
        edge of the lo-face CPML. Under symmetric face_layers these all
        equal ``grid.cpml_layers`` (the legacy scalar behavior).
    dy : float or None
        Y cell size. If None, uses dx (cubic cells).
    z_edges : (nz+1,) array or None
        Cumulative z positions at cell boundaries. If None, uses uniform dx.
    centre : bool
        True places each sample at the CENTRE of its face cell (the two
        in-plane coordinates are cell-edge midpoints; the normal coordinate
        stays on the face's node plane) — the midpoint rule that goes with
        ``collocation="face_centre"``. False keeps the legacy lower-corner
        node of the cell.
    """
    if dy is None:
        dy = dx

    def _z_pos(k):
        if z_edges is not None:
            return z_edges[k]
        return (k - cpml_lo_z) * dx

    def _x_pos(i):
        if x_edges is not None:
            return x_edges[i]
        return (i - cpml_lo_x) * dx

    def _y_pos(j):
        if y_edges is not None:
            return y_edges[j]
        return (j - cpml_lo_y) * dy

    def _inplane(pos_fn, lo, hi):
        if centre:
            return np.array([0.5 * (pos_fn(n) + pos_fn(n + 1))
                             for n in range(lo, hi)])
        return np.array([pos_fn(n) for n in range(lo, hi)])

    if axis == 0:
        j_range, k_range = other_ranges
        x_fixed = _x_pos(idx)
        y = _inplane(_y_pos, j_range[0], j_range[1])
        z = _inplane(_z_pos, k_range[0], k_range[1])
        Y, Z = np.meshgrid(y, z, indexing="ij")
        X = np.full_like(Y, x_fixed)
    elif axis == 1:
        i_range, k_range = other_ranges
        y_fixed = _y_pos(idx)
        x = _inplane(_x_pos, i_range[0], i_range[1])
        z = _inplane(_z_pos, k_range[0], k_range[1])
        X, Z = np.meshgrid(x, z, indexing="ij")
        Y = np.full_like(X, y_fixed)
    else:
        i_range, j_range = other_ranges
        x = _inplane(_x_pos, i_range[0], i_range[1])
        y = _inplane(_y_pos, j_range[0], j_range[1])
        X, Y = np.meshgrid(x, y, indexing="ij")
        Z = np.full_like(X, _z_pos(idx))

    return np.stack([X, Y, Z], axis=-1)












def _require_numpy_far_field(ff, operation):
    """Name unsupported host post-processing before NumPy reads a tracer."""
    import jax

    from rfx._traced_refusal import TracedStructureRefusal
    from rfx.core.jax_utils import is_tracer
    if any(is_tracer(x) for x in jax.tree_util.tree_leaves(ff)):
        raise TracedStructureRefusal(
            f'ntff:numpy-postprocessing: {operation} requires concrete far-field inputs')


def _double_field(ff: FarFieldResult) -> tuple[np.ndarray, np.ndarray]:
    """E_theta and E_phi in double precision, where a product of two weak complex64 fields is not rounded to zero."""
    return np.asarray(ff.E_theta, np.complex128), np.asarray(ff.E_phi, np.complex128)


def _squared_field(ff: FarFieldResult) -> np.ndarray:
    """``|E_theta|^2 + |E_phi|^2`` in double precision."""
    return sum(np.abs(field) ** 2 for field in _double_field(ff))


def radiation_pattern(ff: FarFieldResult) -> np.ndarray:
    """Normalized radiation pattern in dB.

    Returns (n_freqs, n_theta, n_phi) array.

    For a periodic cell this is the pattern of one cell with its currents in the array, not of the array.
    """
    _require_numpy_far_field(ff, "radiation_pattern")
    power = _squared_field(ff)
    peak = np.max(power, axis=(1, 2), keepdims=True)
    safe_peak = np.where(peak > 0, peak, 1.0)
    return 10 * np.log10(np.maximum(power / safe_peak, 1e-10))


def _in_normal_range(ff: FarFieldResult, xp):
    """Both field components times 2**exponent, one exponent per frequency, and the exponents.

    The largest part ends between 1/2 and 1.

    For a quantity that does not depend on the strength of the source. The square of a weak field, or its share in a
    sum over the angles, can fall below the smallest number of the dtype. A power of two adds no rounding, and the
    factor is a constant of the derivative. A frequency without field stays zero.
    """
    fields, exponent = over_power_of_two(ff.E_theta, ff.E_phi, axis=(1, 2), xp=xp)
    return *fields, -exponent[:, 0, 0]


def directivity(ff: FarFieldResult) -> np.ndarray:
    """Directivity in dBi for each frequency.

    Integrates radiated power over the full sphere with periodic trapezoid
    weights in φ (a repeated 0/2π seam sample counted once) and the
    gradient weights in θ
    and computes D = 4π U_max / P_rad. Requires full-sphere coverage;
    a single phi cut assumes an axisymmetric pattern.
    The value does not depend on the strength of the source; a frequency
    without any field reads -100.

    In a model with periodic faces it is the directivity per cell of the
    infinite array toward its strongest lobe; any angles will do.

    Returns (n_freqs,) array.
    """
    from rfx.core.jax_utils import is_tracer
    lobes = ff.array_lobes
    read = (ff.E_theta, ff.E_phi) if lobes is None else (lobes.E_theta, lobes.E_phi, lobes.solid_angle)
    xp = jnp if any(map(is_tracer, read)) else np
    if lobes is not None:
        leaves = xp.asarray(lobes.solid_angle) > 0
        fields, _ = over_power_of_two(*(xp.where(leaves, field, 0) for field in read[:2]), axis=1, xp=xp)
        lobes = lobes._replace(E_theta=fields[0], E_phi=fields[1])
        P_rad = lobes.power
        peak = lobes.intensity.max(axis=1, initial=0.0)
        return 10 * xp.log10(xp.maximum(4 * np.pi * peak / xp.where(P_rad > 0, P_rad, 1.0), 1e-10))
    E_theta, E_phi, _ = _in_normal_range(ff, xp)
    power = xp.abs(E_theta) ** 2 + xp.abs(E_phi) ** 2
    P_rad = integrate_radiated_power(power, ff.theta, ff.phi)

    U_max = xp.max(power, axis=(1, 2))
    safe_P = xp.where(P_rad > 0, P_rad, 1.0)

    D = 4 * np.pi * U_max / safe_P
    return 10 * xp.log10(xp.maximum(D, 1e-10))


def axial_ratio(ff: FarFieldResult) -> np.ndarray:
    """Axial ratio (AR) of far-field polarization.

    AR = |E_major| / |E_minor| (≥ 1). AR = 1 for circular, ∞ for linear.
    It does not depend on the strength of the field.

    Returns (n_freqs, n_theta, n_phi) array.
    """
    _require_numpy_far_field(ff, "axial_ratio")
    E_th, E_ph = _double_field(ff)

    S0 = np.abs(E_th)**2 + np.abs(E_ph)**2
    S3 = 2 * np.imag(E_th * np.conj(E_ph))

    safe_S0 = np.where(S0 > 0, S0, 1.0)

    sin2chi = np.clip(S3 / safe_S0, -1.0, 1.0)
    chi = 0.5 * np.arcsin(sin2chi)

    tan_chi = np.tan(chi)
    safe_tan = np.where(np.abs(tan_chi) > 1e-10, tan_chi, 1e-10)
    AR = np.abs(1.0 / safe_tan)
    AR = np.minimum(AR, _LINEAR_AXIAL_RATIO_CAP)
    return AR


def axial_ratio_dB(ff: FarFieldResult) -> np.ndarray:
    """Axial ratio in dB. 0 dB = circular, large = linear."""
    _require_numpy_far_field(ff, "axial_ratio_dB")
    return 20 * np.log10(axial_ratio(ff))


def polarization_tilt(ff: FarFieldResult) -> np.ndarray:
    """Polarization tilt angle (orientation of major axis) in radians.

    Returns (n_freqs, n_theta, n_phi) array.
    """
    _require_numpy_far_field(ff, "polarization_tilt")
    E_th, E_ph = _double_field(ff)

    a2 = np.abs(E_th)**2
    b2 = np.abs(E_ph)**2
    c = E_th * np.conj(E_ph)

    S1 = a2 - b2
    S2 = 2 * np.real(c)

    return 0.5 * np.arctan2(S2, S1)


def polarization_sense(ff: FarFieldResult) -> np.ndarray:
    """Polarization sense: +1 = RHCP, -1 = LHCP, 0 = linear.

    A direction is linear when its circular part is within the rounding of the
    recorded surface fields, which are complex64 also where the far field itself
    is complex128: |S3| at most 4 epsilon of float32 times S0, an axial ratio
    above 130 dB. Any larger circular part has a hand; read ``axial_ratio_dB``
    beside it to see whether that part matters.

    Returns (n_freqs, n_theta, n_phi) array of integers.
    """
    _require_numpy_far_field(ff, "polarization_sense")
    E_th, E_ph = _double_field(ff)
    S0 = np.abs(E_th)**2 + np.abs(E_ph)**2
    S3 = 2 * np.imag(E_th * np.conj(E_ph))
    linear = np.abs(S3) <= 4 * np.finfo(np.float32).eps * S0
    return np.where(linear, 0, np.sign(S3)).astype(int)


"""Far-field transforms of near-to-far-field surface records."""



if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from rfx.model.graded_grid import NonUniformGrid

import jax

from rfx.grid import (
    C0,  # noqa: F811
    Grid,  # noqa: F811
)


def _direction_basis(TH, PH):
    sth, cth = np.sin(TH), np.cos(TH)
    sph, cph = np.sin(PH), np.cos(PH)

    r_hat = np.stack([sth * cph, sth * sph, cth], axis=-1)
    th_hat = np.stack([cth * cph, cth * sph, -sth], axis=-1)
    ph_hat = np.stack([-sph, cph, np.zeros_like(sth)], axis=-1)

    return r_hat, th_hat, ph_hat


def _face_geometry(box, grid):
    dx = grid.dx
    dy = getattr(grid, 'dy', dx)
    dz_arr = getattr(grid, 'dz', None)
    dx_arr = getattr(grid, 'dx_arr', None)
    dy_arr = getattr(grid, 'dy_arr', None)
    pads = _ntff_face_pads(grid, box)
    cpml_lo_x, cpml_lo_y, cpml_lo_z = (pads[f"{axis}_lo"] for axis in _AXIS_NAMES)
    i0, i1 = box.i_lo, box.i_hi
    j0, j1 = box.j_lo, box.j_hi
    k0, k1 = box.k_lo, box.k_hi
    face_centre = bool(getattr(box, "face_centre", False))

    def _edges(d_arr, cpml_lo):
        if d_arr is None:
            return None
        e = np.concatenate([[0.0], np.cumsum(np.asarray(d_arr, dtype=np.float64))])
        return e - e[cpml_lo]

    z_edges = _edges(dz_arr, cpml_lo_z)
    x_edges = _edges(dx_arr, cpml_lo_x)
    y_edges = _edges(dy_arr, cpml_lo_y)
    inplane_graded = x_edges is not None or y_edges is not None

    def _cells(d_arr, scalar, lo, hi):
        if d_arr is None:
            return np.full(hi - lo, float(scalar))
        return np.asarray(d_arr, dtype=np.float64)[lo:hi]

    def _face_dS_full(axis, other_ranges):
        (a0, a1), (b0, b1) = other_ranges
        if axis == 0:
            d1 = _cells(dy_arr, dy, a0, a1)
            d2 = _cells(dz_arr, dx, b0, b1)
        elif axis == 1:
            d1 = _cells(dx_arr, dx, a0, a1)
            d2 = _cells(dz_arr, dx, b0, b1)
        else:
            d1 = _cells(dx_arr, dx, a0, a1)
            d2 = _cells(dy_arr, dy, b0, b1)
        return d1[:, None] * d2[None, :]

    def _face_dS(axis, k_lo, k_hi):
        if dz_arr is not None and axis in (0, 1):
            dz_face = np.asarray(dz_arr[k_lo:k_hi], dtype=np.float64)
            d_perp = dy if axis == 0 else dx
            return d_perp * dz_face
        return _scalar_face_dS(axis, dx, dy, dx)

    face_specs = [
        ('x_lo', 0, -1, i0, ((j0, j1), (k0, k1))),
        ('x_hi', 0, +1, i1, ((j0, j1), (k0, k1))),
        ('y_lo', 1, -1, j0, ((i0, i1), (k0, k1))),
        ('y_hi', 1, +1, j1, ((i0, i1), (k0, k1))),
        ('z_lo', 2, -1, k0, ((i0, i1), (j0, j1))),
        ('z_hi', 2, +1, k1, ((i0, i1), (j0, j1))),
    ]

    for name, axis, sign, face_idx, other_ranges in face_specs:
        n1 = other_ranges[0][1] - other_ranges[0][0]
        if n1 <= 0 or other_ranges[1][1] <= other_ranges[1][0]:
            continue
        pos = _face_positions(axis, face_idx, other_ranges, dx,
                              cpml_lo_x, cpml_lo_y, cpml_lo_z,
                              dy=dy, z_edges=z_edges,
                              x_edges=x_edges, y_edges=y_edges,
                              centre=face_centre)
        pos_flat = pos.reshape(-1, 3)
        if inplane_graded:
            dS_flat = _face_dS_full(axis, other_ranges).reshape(-1)
        else:
            k_range = other_ranges[1] if axis in (0, 1) else None
            if k_range is not None:
                dS_k = _face_dS(axis, k_range[0], k_range[1])
                if np.ndim(dS_k) > 0:
                    dS_flat = np.tile(dS_k, n1)
                else:
                    dS_flat = dS_k
            else:
                dS_flat = _face_dS(axis, 0, 0)

        yield name, axis, sign, pos_flat, dS_flat


_FACE_SUM_BYTES = 2.5e8
_CELL_SUM_TERMS = 5e8


def compute_far_field(
    ntff_data: NTFFData | _WitnessNTFFData,
    box: NTFFBox,
    grid: Grid,
    theta: np.ndarray,
    phi: np.ndarray,
) -> FarFieldResult:
    """Compute far-field radiation pattern from NTFF DFT data.

    Every face cell contributes one sample of the equivalent surface
    currents J = n x H and M = -n x E, weighted by the cell's area and
    phased by its position. Where that sample is taken is what decides the
    order of the rule: with ``box.collocation == "face_centre"`` it sits at
    the centre of the cell, matching what ``accumulate_ntff`` stored there,
    and the sum is a midpoint rule — second order in the cell size. With
    ``"node"`` (the legacy layout, and the default for a hand-built box) it
    sits at the cell's lower-corner node, which is a left-endpoint
    rectangle rule — first order.

    The cells of a face lie on a lattice, so the phase of a cell is a product
    of one factor per axis and the sum runs over one axis after the other.
    The directions are taken in groups that keep the arrays of this sum below
    250 MB, whatever the size of the pattern.

    Automatically dispatches to the JAX-differentiable implementation
    when called inside ``jax.grad`` or other JAX tracing contexts.
    Use this function for both post-processing and optimization objectives.

    Parameters
    ----------
    ntff_data : NTFFData
        Accumulated frequency-domain tangential fields.
    box : NTFFBox
    grid : Grid
    theta : (n_theta,) array in radians [0, pi]
    phi : (n_phi,) array in radians [0, 2*pi]

    Returns
    -------
    FarFieldResult
        With periodic faces it also holds ``array_lobes``, what one cell
        radiates inside the infinite array.
    """
    import jax

    if not box.face_centre:
        _refuse_traced_ntff_grid(grid)
    from rfx.core.jax_utils import is_tracer
    if any(is_tracer(leaf) for leaf in
           jax.tree_util.tree_leaves((ntff_data, box, grid, theta, phi))):
        return compute_far_field_jax(ntff_data, box, grid, theta, phi)
    theta = np.asarray(theta, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    freqs = np.asarray(box.freqs, dtype=np.float64)
    nf = len(freqs)
    k_arr = 2 * np.pi * freqs / C0

    TH, PH = np.meshgrid(theta, phi, indexing="ij")
    r_hat, th_hat, ph_hat = _direction_basis(TH, PH)
    n_th, n_ph = len(theta), len(phi)
    r_flat = r_hat.reshape(-1, 3)
    n_dir = r_flat.shape[0]

    N_total = np.zeros((nf, n_dir, 3), dtype=np.complex128)
    L_total = np.zeros((nf, n_dir, 3), dtype=np.complex128)

    for name, axis, sign, pos_flat, dS_flat in _face_geometry(box, grid):
        face_np = np.asarray(getattr(ntff_data, name), dtype=np.complex128)
        if 0 in face_np.shape[1:3]:
            continue
        fields_flat = face_np.reshape(nf, -1, 4)

        J, M = _surface_currents(fields_flat, axis, sign)

        n1, n2 = face_np.shape[1:3]
        lattice = np.asarray(pos_flat).reshape(n1, n2, 3)
        lines = lattice[:, 0].T, (lattice[0] - lattice[0, 0]).T
        area = np.broadcast_to(dS_flat, n1 * n2)[:, None]
        width = max(1, int(_FACE_SUM_BYTES // (32 * (n1 + 7 * n2))))
        for start in range(0, n_dir, width):
            part = slice(start, start + width)
            first, second = (r_flat[part] @ line for line in lines)
            for fi in range(nf):
                weighted = np.concatenate([J[fi], M[fi]], axis=-1) * area
                rows = np.exp(1j * k_arr[fi] * first) @ weighted.reshape(n1, -1)
                total = np.einsum("db,dbj->dj", np.exp(1j * k_arr[fi] * second), rows.reshape(-1, n2, 6))
                N_total[fi, part] += total[:, :3]
                L_total[fi, part] += total[:, 3:]

    th_flat = th_hat.reshape(-1, 3)
    ph_flat = ph_hat.reshape(-1, 3)

    N_th = np.sum(N_total * th_flat[None, :, :], axis=-1)
    N_ph = np.sum(N_total * ph_flat[None, :, :], axis=-1)
    L_th = np.sum(L_total * th_flat[None, :, :], axis=-1)
    L_ph = np.sum(L_total * ph_flat[None, :, :], axis=-1)

    E_theta = np.zeros((nf, n_dir), dtype=np.complex128)
    E_phi = np.zeros((nf, n_dir), dtype=np.complex128)
    for fi in range(nf):
        jk = 1j * k_arr[fi]
        E_theta[fi] = -jk / (4 * np.pi) * (L_ph[fi] + ETA_0 * N_th[fi])
        E_phi[fi] = jk / (4 * np.pi) * (L_th[fi] - ETA_0 * N_ph[fi])

    result = FarFieldResult(
        E_theta=E_theta.reshape(nf, n_th, n_ph),
        E_phi=E_phi.reshape(nf, n_th, n_ph),
        theta=theta,
        phi=phi,
        freqs=freqs,
        array_lobes=jax.tree.map(np.asarray, _array_lobes(ntff_data, box, grid)),
    )
    if box.witness is not None:
        from rfx.measurement.ntff_witness import judge_far_field
        result = result._replace(witness=judge_far_field(result, ntff_data, box.witness))
    return result


def _angles(direction, xp):
    """The unit vectors of increasing theta and phi at each unit vector."""
    x, y, z = (direction[..., axis] for axis in range(3))
    phi = xp.arctan2(y, x)
    theta = xp.arctan2(xp.hypot(x, y), z)
    zero = xp.zeros_like(z)
    return (xp.stack([xp.cos(theta) * xp.cos(phi), xp.cos(theta) * xp.sin(phi), -xp.sin(theta)], axis=-1),
            xp.stack([-xp.sin(phi), xp.cos(phi), zero], axis=-1))


def _lobe_directions(box, grid, rdtype):
    """Unit vectors and solid angles of the broadside and grating lobes of one cell.

    With every cell in phase the field of the array is that of one cell times a
    sum of phases, which is nonzero only where the wavenumber along each periodic
    axis is a multiple of 2 pi / period.
    """
    from rfx._internal._periodic import host_cells
    from rfx._traced_refusal import TracedStructureRefusal
    from rfx.core.jax_utils import is_tracer
    from rfx.model.graded_admission import nominal_cells

    periodic = [a for a in range(3) if _AXIS_NAMES[a] in grid.periodic_axes]
    opened = [a for a in range(3) if a not in periodic]
    freqs = jnp.asarray(box.freqs, dtype=rdtype)
    if not opened:
        empty = jnp.zeros((freqs.size, 0, 3), dtype=rdtype)
        return empty, empty[..., 0]
    f_top = _highest(box.freqs) if box.f_top is None else float(box.f_top)
    if f_top is None:
        raise TracedStructureRefusal(
            "ntff:traced-frequencies: the number of grating lobes of a periodic cell needs "
            "concrete far-field frequencies")
    k_top = 2 * np.pi * f_top / C0
    lengths, bounds = [], []
    for axis in range(3):
        cells = host_cells(grid, axis)
        if is_tracer(cells):
            nominal = nominal_cells(grid, axis, padded=True)
            if nominal is None:
                raise TracedStructureRefusal(
                    "ntff:traced-period: the number of grating lobes of a cell with traced widths needs "
                    f"nominal widths along {_AXIS_NAMES[axis]}")
            bounds.append(2 * float(np.sum(nominal)))
        else:
            bounds.append(float(np.sum(cells)))
        lengths.append(jnp.sum(jnp.asarray(cells, dtype=rdtype)))
    orders = [np.arange(-n, n + 1) for n in (int(k_top * bounds[a] / (2 * np.pi)) for a in periodic)]
    wavelength = (C0 / freqs)[:, None]
    grids = [o.ravel() for o in np.meshgrid(*orders, indexing="ij")]
    along = [jnp.asarray(o, dtype=rdtype) * wavelength / lengths[a] for a, o in zip(periodic, grids)]
    rest = 1 - sum(u ** 2 for u in along)
    leaves = rest > 1e-6
    normal = jnp.sqrt(jnp.where(leaves, rest, 1))
    if len(opened) == 1:
        turns: list[tuple] = [(1.0,), (-1.0,)]
        area = lengths[periodic[0]] * lengths[periodic[1]]
        weight = wavelength ** 2 / (area * normal)
    else:
        reach = np.hypot(*(bounds[a] for a in opened))
        n = 2 * int(k_top * reach) + 32
        turn = 2 * np.pi * np.arange(n) / n
        turns = list(zip(np.cos(turn), np.sin(turn)))
        weight = jnp.broadcast_to(wavelength / lengths[periodic[0]] * (2 * np.pi / n), normal.shape)
    parts = [None] * 3
    for axis, u in zip(periodic, along):
        parts[axis] = jnp.concatenate([jnp.where(leaves, u, 0)] * len(turns), axis=1)
    for i, axis in enumerate(opened):
        parts[axis] = jnp.concatenate([normal * turn[i] for turn in turns], axis=1)
    return (jnp.stack(parts, axis=-1).astype(rdtype),
            jnp.concatenate([jnp.where(leaves, weight, 0)] * len(turns), axis=1).astype(rdtype))


def _array_lobes(ntff_data, box, grid, *, max_phase_bytes=2.5e8):
    """What one cell radiates inside the infinite array, or None without periodic faces.

    The transform of the whole box is taken in the directions of the lobes. On an
    axis the box spans, its two faces are the same plane of neighbouring cells and
    cancel there, so material that runs through the periodic faces is counted.
    """
    if not getattr(grid, "periodic_axes", ""):
        return None
    faces = [face for name in ("x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi")
             if (face := getattr(ntff_data, name, None)) is not None]
    cdtype = jnp.result_type(*(jnp.asarray(f).dtype for f in faces), 1j)
    rdtype = jnp.finfo(cdtype).dtype
    direction, solid_angle = _lobe_directions(box, grid, rdtype)
    nf, nd = solid_angle.shape
    k = 2 * jnp.pi * jnp.asarray(box.freqs, dtype=rdtype) / C0
    stacked = _stacked_face_inputs(ntff_data, box, grid, rdtype)
    if stacked is None or nd == 0:
        zero = jnp.zeros((nf, nd), dtype=cdtype)
        return ArrayLobes(zero, zero, direction, solid_angle)
    J, M, pos, w = stacked
    th_hat, ph_hat = _angles(direction, jnp)

    @jax.checkpoint
    def field(index):
        f, d = index // nd, index % nd
        phase = w * jnp.exp(1j * k[f] * jnp.matmul(pos, direction[f, d], precision=HIGHEST))
        N, L = (jnp.einsum("ac,acj->j", phase, currents[:, f], precision=HIGHEST) for currents in (J, M))
        scale = 1j * k[f] / (4 * jnp.pi)
        th, ph = th_hat[f, d], ph_hat[f, d]
        return -scale * (L @ ph + ETA_0 * (N @ th)), scale * (L @ th - ETA_0 * (N @ ph))

    batch = max(1, min(nf * nd, int(max_phase_bytes // (16 * w.size))))
    e_theta, e_phi = jax.lax.map(field, jnp.arange(nf * nd), batch_size=batch)
    return ArrayLobes(e_theta.reshape(nf, nd), e_phi.reshape(nf, nd), direction, solid_angle)


def compute_far_field_jax(
    ntff_data: NTFFData | _WitnessNTFFData,
    box: NTFFBox,
    grid: Grid | NonUniformGrid,
    theta: ArrayLike,
    phi: ArrayLike,
    *,
    max_phase_bytes: float = 4e9,
) -> FarFieldResult:
    """JAX-differentiable far-field computation for use inside jax.grad.

    Same physics as ``compute_far_field`` — including its face-cell sample
    placement, which is the midpoint rule when the box says
    ``collocation="face_centre"`` and the legacy corner-node rule when it
    says ``"node"`` — but uses ``jnp`` throughout, enabling end-to-end
    differentiation for far-field optimization.

    ``max_phase_bytes`` sizes the batches of flattened (theta, phi) pairs, and
    of frequency bins if necessary. It budgets 16 bytes for each bin, direction
    and cell of the largest face. Above 5e8 terms (bins x directions x cells of
    all faces) the sum runs over one axis of a face after the other and never
    forms that array, so a batch takes less than the budget on a face of eight
    or more cells a side. Below, it adds cell by cell, which compiles faster.
    The smallest batch is one direction and one bin over the full face.
    Each sum over surface cells is independent, so splitting changes only
    floating-point rounding. Pass ``float("inf")`` to force a single pass.
    """
    if not box.face_centre:
        _refuse_traced_ntff_grid(grid)
    static_theta, static_phi = theta, phi
    _require_frequency_records(ntff_data, box.freqs)
    faces = [getattr(ntff_data, name) for name in
             ("x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi")
             if getattr(ntff_data, name, None) is not None]
    cdtype = jnp.result_type(*faces, 1j)
    rdtype = jnp.finfo(cdtype).dtype
    theta = jnp.asarray(theta, dtype=rdtype)
    phi = jnp.asarray(phi, dtype=rdtype)
    freqs = jnp.asarray(box.freqs, dtype=rdtype)
    nf = freqs.shape[0]
    k_arr = 2 * jnp.pi * freqs / C0

    TH, PH = (a.ravel() for a in jnp.meshgrid(theta, phi, indexing="ij"))
    sth, cth = jnp.sin(TH), jnp.cos(TH)
    sph, cph = jnp.sin(PH), jnp.cos(PH)
    r_hat = jnp.stack([sth * cph, sth * sph, cth], axis=-1)
    th_hat = jnp.stack([cth * cph, cth * sph, -sth], axis=-1)
    ph_hat = jnp.stack([-sph, cph, jnp.zeros_like(sth)], axis=-1)
    nd = theta.size * phi.size
    n_cells = max((f.shape[1] * f.shape[2] for f in faces), default=0)
    by_cell = nf * nd * sum(f.shape[1] * f.shape[2] for f in faces) <= _CELL_SUM_TERMS
    bin_width, direction_width = nf, nd
    if nf and nd and n_cells and np.isfinite(max_phase_bytes):
        capacity = max(1, int(max_phase_bytes // (16 * n_cells)))
        bin_width = min(nf, capacity)
        direction_width = min(nd, capacity // bin_width)

    def transform_chunk(stacked, k, directions):
        acc_dtype = cdtype if stacked is None else jnp.result_type(
            cdtype, directions, k, *stacked)
        zeros = jnp.zeros((k.size, directions.shape[0], 6), dtype=acc_dtype)

        if stacked is None:
            return zeros
        J, M, pos, w = stacked

        @jax.checkpoint
        def cell_step(carry, face):
            J, M, pos, w = face
            dot = jnp.matmul(directions, pos.T, precision=HIGHEST)
            phase = jnp.exp(1j * k[:, None, None] * dot[None, :, :])
            currents = jnp.concatenate((J, M), axis=-1) * w[None, :, None]
            contribution = jnp.einsum("fdc,fcj->fdj", phase, currents, precision=HIGHEST)
            return (carry + contribution).astype(acc_dtype), None

        if by_cell:
            return jax.lax.scan(cell_step, zeros, stacked, unroll=1)[0]
        shapes = [np.shape(face)[1:3] for face in _read_faces(ntff_data).values()]
        most = tuple(np.max([sorted(shape, reverse=True) for shape in shapes], axis=0))

        def turn(points):
            return jnp.exp(1j * k[:, None, None] * jnp.matmul(directions, points.T, precision=HIGHEST)[None])

        def lattice(i, n1, n2):
            n, points = n1 * n2, pos[i, :n1 * n2].reshape(n1, n2, 3)
            currents = jnp.concatenate((J[i, :, :n], M[i, :, :n]), axis=-1) * w[i, None, :n, None]
            currents = currents.reshape(k.size, n1, n2, 6)
            if n2 > n1:
                n1, n2, points, currents = n2, n1, points.swapaxes(0, 1), currents.swapaxes(1, 2)
            pad = most[0] - n1, most[1] - n2
            currents = jnp.pad(currents, ((0, 0), (0, pad[0]), (0, pad[1]), (0, 0)))
            return (currents.reshape(k.size, most[0], -1),
                    jnp.pad(points[:, 0], ((0, pad[0]), (0, 0))),
                    jnp.pad(points[0] - points[0, 0], ((0, pad[1]), (0, 0))))

        @jax.checkpoint
        def face_step(carry, face):
            currents, first, second = face
            rows = jnp.matmul(turn(first), currents, precision=HIGHEST).reshape(k.size, -1, most[1], 6)
            total = jnp.einsum("fdb,fdbj->fdj", turn(second), rows, precision=HIGHEST)
            return (carry + total).astype(acc_dtype), None

        faces = jax.tree.map(lambda *parts: jnp.stack(parts), *(lattice(i, *shape) for i, shape in enumerate(shapes)))
        totals, _ = jax.lax.scan(face_step, zeros, faces, unroll=1)
        return totals

    def chunks(values, width):
        padding = -values.shape[0] % width
        pads = ((0, padding),) + ((0, 0),) * (values.ndim - 1)
        return jnp.pad(values, pads, mode="edge").reshape(-1, width, *values.shape[1:])

    def transform_bins(stacked, k):
        if direction_width == nd:
            return transform_chunk(stacked, k, r_hat)

        @jax.checkpoint
        def directions(batch):
            return transform_chunk(stacked, k, batch)

        batches = jax.lax.map(directions, chunks(r_hat, direction_width))
        return batches.swapaxes(0, 1).reshape(k.size, -1, 6)[:, :nd]

    stacked = _stacked_face_inputs(ntff_data, box, grid, rdtype)
    if bin_width == nf or stacked is None:
        totals = transform_bins(stacked, k_arr)
    else:
        J, M, pos, w = stacked

        @jax.checkpoint
        def bins(indices):
            return transform_bins((J[:, indices], M[:, indices], pos, w), k_arr[indices])

        batches = jax.lax.map(bins, chunks(jnp.arange(nf), bin_width))
        totals = batches.reshape(-1, nd, 6)[:nf]

    N_total, L_total = totals[..., :3], totals[..., 3:]
    N_th = jnp.sum(N_total * th_hat[None, :, :], axis=-1)
    N_ph = jnp.sum(N_total * ph_hat[None, :, :], axis=-1)
    L_th = jnp.sum(L_total * th_hat[None, :, :], axis=-1)
    L_ph = jnp.sum(L_total * ph_hat[None, :, :], axis=-1)

    jk = 1j * k_arr[:, None]
    E_theta = -jk / (4 * jnp.pi) * (L_ph + ETA_0 * N_th)
    E_phi = jk / (4 * jnp.pi) * (L_th - ETA_0 * N_ph)

    return FarFieldResult(
        E_theta=E_theta.reshape(nf, theta.size, phi.size),
        E_phi=E_phi.reshape(nf, theta.size, phi.size),
        theta=static_theta,
        phi=static_phi,
        freqs=freqs,
        array_lobes=_array_lobes(ntff_data, box, grid),
    )


def _read_faces(ntff_data):
    """The present faces with at least one cell, by name; the transform reads only these."""
    return {name: face for name in ("x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi")
            if (face := getattr(ntff_data, name, None)) is not None
            and 0 not in np.shape(face)[1:3]}


def _require_frequency_records(ntff_data, freqs) -> None:
    """Refuse a face with cells whose record count differs from the box's frequency bins."""
    n_freqs = int(np.shape(freqs)[0])
    for name, face in _read_faces(ntff_data).items():
        if int(np.shape(face)[0]) != n_freqs:
            raise ValueError(f"NTFFData.{name} holds {int(np.shape(face)[0])} frequency "
                             f"records; the box declares {n_freqs} bins")


def _stacked_face_inputs(ntff_data, box, grid, rdtype):
    """The present faces' currents, cell positions and cell areas, stacked.

    Returns ``(J, M, pos, w)`` with shapes (n_faces, n_f, n_c,max, 3),
    (n_faces, n_f, n_c,max, 3), (n_faces, n_c,max, 3) and
    (n_faces, n_c,max), faces in the order x_lo, x_hi, y_lo, y_hi, z_lo,
    z_hi, or ``None`` when no face is present. An empty face is not
    stacked; a ``None`` face raises ``ValueError``. Each face is padded
    on its cell axis to the largest face's cell count with zero currents,
    zero weight and position 0.0, so a padded cell adds exactly zero.
    """
    dx = grid.dx
    dy = getattr(grid, 'dy', dx)
    dz_arr = getattr(grid, 'dz', None)
    dx_arr = getattr(grid, 'dx_arr', None)
    dy_arr = getattr(grid, 'dy_arr', None)
    pads = _ntff_face_pads(grid, box)
    cpml_lo_x, cpml_lo_y, cpml_lo_z = (pads[f"{axis}_lo"] for axis in _AXIS_NAMES)
    i0, i1 = box.i_lo, box.i_hi
    j0, j1 = box.j_lo, box.j_hi
    k0, k1 = box.k_lo, box.k_hi
    face_centre = bool(getattr(box, "face_centre", False))

    def _edges_j(d_arr, cpml_lo):
        if d_arr is None:
            return None
        dj = jnp.asarray(d_arr, dtype=rdtype)
        e = jnp.concatenate([jnp.zeros(1, dtype=rdtype), jnp.cumsum(dj)])
        return e - e[cpml_lo]

    dz_jnp = jnp.asarray(dz_arr, dtype=rdtype) if dz_arr is not None else None
    z_edges = _edges_j(dz_arr, cpml_lo_z)
    x_edges = _edges_j(dx_arr, cpml_lo_x)
    y_edges = _edges_j(dy_arr, cpml_lo_y)
    inplane_graded = x_edges is not None or y_edges is not None

    def _cells_j(d_arr, scalar, lo, hi):
        if d_arr is None:
            return jnp.full((hi - lo,), float(scalar), dtype=rdtype)
        return jnp.asarray(d_arr, dtype=rdtype)[lo:hi]

    def _face_dS_full_j(axis, other_ranges):
        (a0, a1), (b0, b1) = other_ranges
        if axis == 0:
            d1, d2 = _cells_j(dy_arr, dy, a0, a1), _cells_j(dz_arr, dx, b0, b1)
        elif axis == 1:
            d1, d2 = _cells_j(dx_arr, dx, a0, a1), _cells_j(dz_arr, dx, b0, b1)
        else:
            d1, d2 = _cells_j(dx_arr, dx, a0, a1), _cells_j(dy_arr, dy, b0, b1)
        return d1[:, None] * d2[None, :]

    def _face_dS_jax(axis, k_lo, k_hi):
        if dz_arr is not None and axis in (0, 1):
            dz_face = dz_jnp[k_lo:k_hi]
            d_perp = dy if axis == 0 else dx
            return d_perp * dz_face
        return _scalar_face_dS(axis, dx, dy, dx)

    face_specs = [
        ("x_lo", 0, -1, i0, ((j0, j1), (k0, k1))),
        ("x_hi", 0, +1, i1, ((j0, j1), (k0, k1))),
        ("y_lo", 1, -1, j0, ((i0, i1), (k0, k1))),
        ("y_hi", 1, +1, j1, ((i0, i1), (k0, k1))),
        ("z_lo", 2, -1, k0, ((i0, i1), (j0, j1))),
        ("z_hi", 2, +1, k1, ((i0, i1), (j0, j1))),
    ]

    per_face = []
    for name, axis, sign, face_idx, other_ranges in face_specs:
        face_dft = getattr(ntff_data, name, None)
        if face_dft is None:
            raise ValueError(f"NTFFData.{name} is None; the far-field transform "
                             "needs every face's DFT record")
        face = jnp.asarray(face_dft)
        nf, n1, n2 = face.shape[0], face.shape[1], face.shape[2]
        if n1 == 0 or n2 == 0:
            continue

        pos = _face_positions_jax(axis, face_idx, other_ranges, dx,
                                  cpml_lo_x, cpml_lo_y, cpml_lo_z,
                                  dy=dy, z_edges=z_edges,
                                  x_edges=x_edges, y_edges=y_edges,
                                  centre=face_centre)
        pos_flat = pos.reshape(-1, 3)
        fields_flat = face.reshape(nf, -1, 4)

        J, M = _surface_currents_jax(fields_flat, axis, sign)

        if inplane_graded:
            dS_flat = _face_dS_full_j(axis, other_ranges).reshape(-1)
        else:
            k_range = other_ranges[1] if axis in (0, 1) else None
            if k_range is not None:
                dS_k = jnp.asarray(_face_dS_jax(axis, k_range[0], k_range[1]), dtype=rdtype)
                if dS_k.ndim > 0:
                    dS_flat = jnp.tile(dS_k, n1)
                else:
                    dS_flat = dS_k
            else:
                dS_flat = _face_dS_jax(axis, 0, 0)
        dS_flat = jnp.broadcast_to(jnp.asarray(dS_flat, dtype=rdtype), (n1 * n2,))
        per_face.append((J, M, pos_flat, dS_flat))

    if not per_face:
        return None
    n_max = max(int(p[3].shape[0]) for p in per_face)

    def pad_cells(x, axis):
        widths = [(0, 0)] * x.ndim
        widths[axis] = (0, n_max - x.shape[axis])
        return jnp.pad(x, widths, constant_values=0)

    J = jnp.stack([pad_cells(p[0], 1) for p in per_face])
    M = jnp.stack([pad_cells(p[1], 1) for p in per_face])
    pos = jnp.stack([pad_cells(p[2], 0) for p in per_face])
    w = jnp.stack([pad_cells(p[3], 0) for p in per_face])
    return J, M, pos, w


def _scalar_face_dS(axis, dx, dy, dz):
    """Area of one face cell: the product of the two widths that SPAN it.

    An x face is spanned by y and z, a y face by x and z, a z face by x and
    y. This used to be written as ``dx*dy`` for all three, which is right by
    coincidence for the x and z faces of a cubic grid and wrong for the y
    face of any grid whose y cells differ from its z cells.
    """
    if axis == 0:
        return dy * dz
    if axis == 1:
        return dx * dz
    return dx * dy


def _surface_currents_jax(fields, axis, sign):
    """JAX version of _surface_currents."""
    f0, f1, f2, f3 = (fields[..., i] for i in range(4))
    z = jnp.zeros_like(f0)
    s = sign
    if axis == 0:
        J = jnp.stack([z, -s * f3, s * f2], axis=-1)
        M = jnp.stack([z, s * f1, -s * f0], axis=-1)
    elif axis == 1:
        J = jnp.stack([s * f3, z, -s * f2], axis=-1)
        M = jnp.stack([-s * f1, z, s * f0], axis=-1)
    else:
        J = jnp.stack([-s * f3, s * f2, z], axis=-1)
        M = jnp.stack([s * f1, -s * f0, z], axis=-1)
    return J, M


def _face_positions_jax(axis, idx, other_ranges, dx, cpml_lo_x, cpml_lo_y, cpml_lo_z,
                        dy=None, z_edges=None, x_edges=None, y_edges=None,
                        centre=False):
    """JAX version of _face_positions with non-uniform z support.

    ``cpml_lo_*`` are per-axis low-face CPML thicknesses (see the numpy
    twin ``_face_positions`` for semantics). Under symmetric face_layers
    they all equal ``grid.cpml_layers``. ``centre`` places each sample at
    the centre of its face cell (the midpoint rule) instead of the cell's
    lower-corner node.
    """
    if dy is None:
        dy = dx

    def _z_pos(k):
        if z_edges is not None:
            return z_edges[k]
        return (k - cpml_lo_z) * dx

    def _x_pos(i):
        if x_edges is not None:
            return x_edges[i]
        return (i - cpml_lo_x) * dx

    def _y_pos(j):
        if y_edges is not None:
            return y_edges[j]
        return (j - cpml_lo_y) * dy

    def _axis_pos(lo, hi, edges, cpml_lo, d):
        if edges is not None:
            if centre:
                return 0.5 * (edges[lo:hi] + edges[lo + 1:hi + 1])
            return edges[lo:hi]
        base = (jnp.arange(lo, hi) - cpml_lo) * d
        return base + 0.5 * d if centre else base

    if axis == 0:
        j_range, k_range = other_ranges
        x_fixed = _x_pos(idx)
        y = _axis_pos(j_range[0], j_range[1], y_edges, cpml_lo_y, dy)
        z = _axis_pos(k_range[0], k_range[1], z_edges, cpml_lo_z, dx)
        Y, Z = jnp.meshgrid(y, z, indexing="ij")
        X = jnp.full_like(Y, x_fixed)
    elif axis == 1:
        i_range, k_range = other_ranges
        y_fixed = _y_pos(idx)
        x = _axis_pos(i_range[0], i_range[1], x_edges, cpml_lo_x, dx)
        z = _axis_pos(k_range[0], k_range[1], z_edges, cpml_lo_z, dx)
        X, Z = jnp.meshgrid(x, z, indexing="ij")
        Y = jnp.full_like(X, y_fixed)
    else:
        i_range, j_range = other_ranges
        x = _axis_pos(i_range[0], i_range[1], x_edges, cpml_lo_x, dx)
        y = _axis_pos(j_range[0], j_range[1], y_edges, cpml_lo_y, dy)
        X, Y = jnp.meshgrid(x, y, indexing="ij")
        Z = jnp.full_like(X, _z_pos(idx))
    return jnp.stack([X, Y, Z], axis=-1)
