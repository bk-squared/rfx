"""Coax plane V/I extraction, line reflection and two-port wave solve."""

from __future__ import annotations
from rfx.errors import AccuracyWarning
from typing import Any, NamedTuple, TYPE_CHECKING
import jax
import jax.numpy as jnp
from rfx._internal._precision import HIGHEST
from rfx.core.jax_utils import complex_inv
import numpy as np
from rfx.grid import Grid
from rfx.model.coax_stamp import SMA_PIN_RADIUS, SMA_OUTER_RADIUS, PTFE_EPS_R, _require_coaxial_aperture, _coaxial_port_geometry, coax_conductor_cells

if TYPE_CHECKING:
    from rfx.sources.coaxial_port import CoaxialPort


class CoaxialTEMReferencePlaneVI(NamedTuple):
    """Calibrated TEM V/I extracted from a coaxial reference plane.

    ``voltage`` is the radial electric-field line integral from the inner
    conductor to the outer conductor. ``current`` is the azimuthal magnetic
    field loop integral around the center conductor.  Both quantities use the
    public port convention: positive current flows into the device under test.
    """

    voltage: np.ndarray
    current: np.ndarray
    radial_positions_m: np.ndarray
    h_sample_radius_m: float
    inner_radius_m: float
    outer_radius_m: float


class CoaxialTEMCartesianPlaneVI(NamedTuple):
    """TEM V/I extracted from tangential Cartesian field-plane samples.

    The plane-local coordinates are ``u`` and ``v``.  ``e_u/e_v`` and
    ``h_u/h_v`` are tangential field samples on that plane, with arbitrary
    leading axes such as frequency.  This is the adapter needed between a
    frequency-domain FDTD plane dump and :func:`coaxial_tem_reference_plane_vi`.
    """

    vi: CoaxialTEMReferencePlaneVI
    radial_positions_m: np.ndarray
    azimuthal_angles_rad: np.ndarray
    center_uv_m: tuple[float, float]


def coaxial_tem_reference_plane_vi(
    radial_positions_m,
    e_radial_samples,
    h_phi_samples,
    *,
    h_sample_radius_m: float,
    inner_radius: float,
    outer_radius: float,
    eps_r: float = PTFE_EPS_R,
    voltage_sign: float = 1.0,
    current_sign: float = 1.0,
) -> CoaxialTEMReferencePlaneVI:
    """Extract calibrated coaxial TEM voltage/current from field samples.

    Parameters
    ----------
    radial_positions_m:
        1-D sample positions on a radial line from inner to outer conductor.
    e_radial_samples:
        Radial electric field samples.  The last axis must match
        ``radial_positions_m``. Leading axes (for example frequency) are
        preserved in the returned voltage.
    h_phi_samples:
        Azimuthal magnetic field samples around a circular loop at
        ``h_sample_radius_m``. The last axis is averaged over azimuthal sample
        angle. Leading axes are preserved in the returned current.
    h_sample_radius_m:
        Radius of the magnetic-field sampling loop.
    inner_radius, outer_radius, eps_r:
        Coax geometry. ``eps_r`` is validated for consistency with the other
        TEM helpers even though it is not needed by the field integrals.
    voltage_sign, current_sign:
        Optional convention flips for callers whose field orientation differs
        from the public port convention.

    Notes
    -----
    This helper is the calibration primitive for a coaxial reference-plane
    TEM extractor.  It does not run FDTD and does not by itself promote
    ``add_coaxial_port(...)`` to a high-level S-parameter API.
    """

    _validate_coaxial_tem_geometry(inner_radius, outer_radius, eps_r=eps_r)
    radial_positions = np.asarray(radial_positions_m, dtype=np.float64)
    if radial_positions.ndim != 1 or radial_positions.size < 2:
        raise ValueError("radial_positions_m must be a 1-D array with at least two samples")
    if np.any(~np.isfinite(radial_positions)):
        raise ValueError("radial_positions_m must be finite")
    if np.any(np.diff(radial_positions) <= 0.0):
        raise ValueError("radial_positions_m must be strictly increasing")
    if radial_positions[0] < inner_radius or radial_positions[-1] > outer_radius:
        raise ValueError(
            "radial_positions_m must lie within [inner_radius, outer_radius], got "
            f"{radial_positions[0]}..{radial_positions[-1]} outside "
            f"{inner_radius}..{outer_radius}"
        )
    if not np.isfinite(h_sample_radius_m):
        raise ValueError("h_sample_radius_m must be finite")
    if h_sample_radius_m < inner_radius or h_sample_radius_m > outer_radius:
        raise ValueError(
            "h_sample_radius_m must lie within [inner_radius, outer_radius], got "
            f"{h_sample_radius_m}"
        )

    e_radial = np.asarray(e_radial_samples, dtype=np.complex128)
    if e_radial.shape[-1:] != (radial_positions.size,):
        raise ValueError(
            "last axis of e_radial_samples must match radial_positions_m length; "
            f"got {e_radial.shape} vs {radial_positions.size}"
        )
    h_phi = np.asarray(h_phi_samples, dtype=np.complex128)
    if h_phi.ndim == 0:
        raise ValueError("h_phi_samples must have at least one azimuthal sample")
    if h_phi.shape[-1] < 1:
        raise ValueError("h_phi_samples must have at least one azimuthal sample")

    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    voltage = float(voltage_sign) * trapezoid(
        e_radial,
        radial_positions,
        axis=-1,
    )
    current = (
        float(current_sign)
        * 2.0
        * np.pi
        * float(h_sample_radius_m)
        * np.mean(h_phi, axis=-1)
    )
    return CoaxialTEMReferencePlaneVI(
        voltage=np.asarray(voltage, dtype=np.complex128),
        current=np.asarray(current, dtype=np.complex128),
        radial_positions_m=radial_positions,
        h_sample_radius_m=float(h_sample_radius_m),
        inner_radius_m=float(inner_radius),
        outer_radius_m=float(outer_radius),
    )


def coaxial_tem_reference_plane_vi_from_cartesian_plane(
    u_coords_m,
    v_coords_m,
    e_u_samples,
    e_v_samples,
    h_u_samples,
    h_v_samples,
    *,
    center_u_m: float,
    center_v_m: float,
    inner_radius: float,
    outer_radius: float,
    eps_r: float = PTFE_EPS_R,
    radial_positions_m=None,
    h_sample_radius_m: float | None = None,
    azimuthal_angles_rad=None,
    voltage_sign: float = 1.0,
    current_sign: float = 1.0,
) -> CoaxialTEMCartesianPlaneVI:
    """Extract coaxial TEM V/I from Cartesian tangential field-plane samples.

    Parameters
    ----------
    u_coords_m, v_coords_m:
        Strictly increasing coordinate arrays for the two tangential plane
        axes.  Field arrays must use these as their last two dimensions.
    e_u_samples, e_v_samples:
        Tangential electric-field DFT samples on the plane.
    h_u_samples, h_v_samples:
        Tangential magnetic-field DFT samples on the same plane.
    center_u_m, center_v_m:
        Coax center on the sampled plane.
    inner_radius, outer_radius:
        Coax conductor radii in metres.
    radial_positions_m:
        Optional radial integration points.  By default, all available
        positive-``u`` grid coordinates that lie inside ``[inner, outer]`` are
        used, the nodes on the two conductors included, and the part of the
        gap between a conductor and the node nearest to it is added with the
        ``1/r`` law of the TEM field.  The caller may pass a denser grid for
        synthetic or interpolated data.
    h_sample_radius_m:
        Optional radius for the azimuthal H-loop.  Defaults to the geometric
        mean of the inner and outer conductor radii.
    azimuthal_angles_rad:
        Optional loop sample angles.  Defaults to 16 equiangular samples.

    Notes
    -----
    This adapter performs bilinear interpolation and then delegates the actual
    TEM V/I integration to :func:`coaxial_tem_reference_plane_vi`.  It does not
    run FDTD and is not a promoted coaxial S-parameter API.

    The plane-local polar basis is ``r_hat=(cos(theta), sin(theta))`` and ``phi_hat=(-sin(theta), cos(theta))``.
    """

    _validate_coaxial_tem_geometry(inner_radius, outer_radius, eps_r=eps_r)
    u_coords = _validate_monotone_axis(u_coords_m, name="u_coords_m")
    v_coords = _validate_monotone_axis(v_coords_m, name="v_coords_m")
    center_u = float(center_u_m)
    center_v = float(center_v_m)
    if not np.isfinite(center_u) or not np.isfinite(center_v):
        raise ValueError("center_u_m and center_v_m must be finite")

    e_u = _validate_plane_field(e_u_samples, u_coords, v_coords, name="e_u_samples")
    e_v = _validate_plane_field(e_v_samples, u_coords, v_coords, name="e_v_samples")
    h_u = _validate_plane_field(h_u_samples, u_coords, v_coords, name="h_u_samples")
    h_v = _validate_plane_field(h_v_samples, u_coords, v_coords, name="h_v_samples")
    if not (e_u.shape == e_v.shape == h_u.shape == h_v.shape):
        raise ValueError(
            "e_u/e_v/h_u/h_v samples must have identical shapes, got "
            f"{e_u.shape}, {e_v.shape}, {h_u.shape}, {h_v.shape}"
        )

    return _coaxial_plane_vi(
        (e_u, u_coords, v_coords), (h_u, u_coords, v_coords), (h_v, u_coords, v_coords),
        center_u=center_u, center_v=center_v, inner_radius=inner_radius, outer_radius=outer_radius,
        eps_r=eps_r, radial_positions_m=radial_positions_m, h_sample_radius_m=h_sample_radius_m,
        azimuthal_angles_rad=azimuthal_angles_rad, voltage_sign=voltage_sign, current_sign=current_sign)


def _coaxial_plane_vi(e_u, h_u, h_v, *, center_u, center_v, inner_radius, outer_radius, eps_r,
                      radial_positions_m=None, h_sample_radius_m=None, azimuthal_angles_rad=None,
                      voltage_sign=1.0, current_sign=1.0) -> CoaxialTEMCartesianPlaneVI:
    """V/I of field planes given as (samples, u coordinates, v coordinates), each at its own places."""
    u_coords = e_u[1]
    if radial_positions_m is None:
        cell = float(np.min(np.diff(u_coords)))
        rounding = 1e-6 * cell + min(4 * np.finfo(np.float32).eps * float(np.max(np.abs(u_coords))), 1e-2 * cell)
        radial_positions = u_coords - center_u
        radial_positions = np.clip(radial_positions[
            (radial_positions >= inner_radius - rounding) & (radial_positions <= outer_radius + rounding)
        ], inner_radius, outer_radius)
        if not radial_positions.size:
            raise ValueError(
                f"no sample of the plane lies in the coax gap from {inner_radius:g} m to {outer_radius:g} m along +u; "
                f"sample it on cells finer than {cell:g} m, or give radial_positions_m")
    else:
        radial_positions = np.asarray(radial_positions_m, dtype=np.float64)

    if h_sample_radius_m is None:
        h_radius = float(np.sqrt(float(inner_radius) * float(outer_radius)))
    else:
        h_radius = float(h_sample_radius_m)
    if azimuthal_angles_rad is None:
        angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False, dtype=np.float64)
    else:
        angles = np.asarray(azimuthal_angles_rad, dtype=np.float64)
        if angles.ndim != 1 or angles.size < 4:
            raise ValueError("azimuthal_angles_rad must be a 1-D array with at least 4 samples")
        if np.any(~np.isfinite(angles)):
            raise ValueError("azimuthal_angles_rad must be finite")

    e_radial = _interp_bilinear_plane(
        *e_u,
        center_u + radial_positions,
        np.full_like(radial_positions, center_v),
    )

    loop_u = center_u + h_radius * np.cos(angles)
    loop_v = center_v + h_radius * np.sin(angles)
    h_u_loop = _interp_bilinear_plane(*h_u, loop_u, loop_v)
    h_v_loop = _interp_bilinear_plane(*h_v, loop_u, loop_v)
    h_phi = -h_u_loop * np.sin(angles) + h_v_loop * np.cos(angles)

    single = radial_positions.size == 1 and radial_positions_m is None
    vi = coaxial_tem_reference_plane_vi(
        np.array([inner_radius, outer_radius]) if single else radial_positions,
        np.zeros((*e_radial.shape[:-1], 2)) if single else e_radial,
        h_phi,
        h_sample_radius_m=h_radius,
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        eps_r=eps_r,
        voltage_sign=voltage_sign,
        current_sign=current_sign,
    )
    if radial_positions_m is None:
        first, last = radial_positions[0], radial_positions[-1]
        vi = vi._replace(voltage=vi.voltage + float(voltage_sign) * (
            e_radial[..., 0] * first * np.log(first / inner_radius)
            + e_radial[..., -1] * last * np.log(outer_radius / last)))
    return CoaxialTEMCartesianPlaneVI(
        vi=vi,
        radial_positions_m=radial_positions,
        azimuthal_angles_rad=angles,
        center_uv_m=(center_u, center_v),
    )


def coaxial_tem_reference_plane_s11(voltage, current, reference_impedance: float):
    """Convert calibrated TEM V/I phasors to one-port S11.

    The convention is the same power-wave split used by the raw V/I replay
    helpers: ``a = (V + Z0 I) / 2`` and ``b = (V - Z0 I) / 2``.
    """

    voltage = np.asarray(voltage, dtype=np.complex128)
    current = np.asarray(current, dtype=np.complex128)
    z0 = complex(reference_impedance)
    if not np.isfinite(z0) or z0.real <= 0.0 or abs(z0.imag) > 0.0:
        raise ValueError(
            "reference_impedance must be a positive real finite impedance, got "
            f"{reference_impedance}"
        )
    incident = 0.5 * (voltage + z0 * current)
    reflected = 0.5 * (voltage - z0 * current)
    return reflected / incident


def _validate_monotone_axis(values, *, name: str) -> np.ndarray:
    axis = np.asarray(values, dtype=np.float64)
    if axis.ndim != 1 or axis.size < 2:
        raise ValueError(f"{name} must be a 1-D array with at least two samples")
    if np.any(~np.isfinite(axis)):
        raise ValueError(f"{name} must be finite")
    if np.any(np.diff(axis) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing")
    return axis


def _validate_plane_field(
    values,
    u_coords: np.ndarray,
    v_coords: np.ndarray,
    *,
    name: str,
) -> np.ndarray:
    field = np.asarray(values, dtype=np.complex128)
    if field.shape[-2:] != (u_coords.size, v_coords.size):
        raise ValueError(
            f"last two axes of {name} must match u/v coordinate lengths; "
            f"got {field.shape[-2:]} vs {(u_coords.size, v_coords.size)}"
        )
    return field


def _interp_bilinear_plane(
    field: np.ndarray,
    u_coords: np.ndarray,
    v_coords: np.ndarray,
    sample_u: np.ndarray,
    sample_v: np.ndarray,
) -> np.ndarray:
    sample_u = np.asarray(sample_u, dtype=np.float64)
    sample_v = np.asarray(sample_v, dtype=np.float64)
    if sample_u.shape != sample_v.shape:
        raise ValueError(
            "sample_u and sample_v must have identical shapes, got "
            f"{sample_u.shape} vs {sample_v.shape}"
        )
    if np.any(~np.isfinite(sample_u)) or np.any(~np.isfinite(sample_v)):
        raise ValueError("sample coordinates must be finite")
    if (
        sample_u.min(initial=u_coords[0]) < u_coords[0]
        or sample_u.max(initial=u_coords[-1]) > u_coords[-1]
        or sample_v.min(initial=v_coords[0]) < v_coords[0]
        or sample_v.max(initial=v_coords[-1]) > v_coords[-1]
    ):
        raise ValueError("sample coordinates must lie inside the field plane bounds")

    iu1 = np.searchsorted(u_coords, sample_u, side="right")
    iv1 = np.searchsorted(v_coords, sample_v, side="right")
    iu1 = np.clip(iu1, 1, u_coords.size - 1)
    iv1 = np.clip(iv1, 1, v_coords.size - 1)
    iu0 = iu1 - 1
    iv0 = iv1 - 1

    u0 = u_coords[iu0]
    u1 = u_coords[iu1]
    v0 = v_coords[iv0]
    v1 = v_coords[iv1]
    wu = (sample_u - u0) / (u1 - u0)
    wv = (sample_v - v0) / (v1 - v0)

    f00 = field[..., iu0, iv0]
    f10 = field[..., iu1, iv0]
    f01 = field[..., iu0, iv1]
    f11 = field[..., iu1, iv1]
    return (
        f00 * (1.0 - wu) * (1.0 - wv)
        + f10 * wu * (1.0 - wv)
        + f01 * (1.0 - wu) * wv
        + f11 * wu * wv
    )


def _validate_coaxial_tem_geometry(
    inner_radius: float,
    outer_radius: float,
    eps_r: float = 1.0,
    mu_r: float = 1.0,
) -> None:
    if inner_radius <= 0.0:
        raise ValueError(f"inner_radius must be positive, got {inner_radius}")
    if outer_radius <= inner_radius:
        raise ValueError(
            "outer_radius must be larger than inner_radius, got "
            f"{outer_radius} <= {inner_radius}"
        )
    if eps_r <= 0.0:
        raise ValueError(f"eps_r must be positive, got {eps_r}")
    if mu_r <= 0.0:
        raise ValueError(f"mu_r must be positive, got {mu_r}")




def extract_coaxial_plane_vi_from_dft(
    *,
    grid: "Grid",
    port: CoaxialPort,
    plane_axial_index: int,
    ex_dft: np.ndarray,
    ey_dft: np.ndarray,
    hx_dft: np.ndarray,
    hy_dft: np.ndarray,
    eps_r: float = PTFE_EPS_R,
) -> CoaxialTEMCartesianPlaneVI:
    """Pull V/I phasors from DFT plane probes at the coaxial reference plane.

    It takes the DFT-plane outputs as the solver stores them (one per
    Ex/Ey/Hx/Hy component), reads each component at its own place in the
    cell (Ex and Hy half a cell up in x, Ey and Hx half a cell up in y) and
    forms the azimuthal loop integral of
    :func:`coaxial_tem_reference_plane_vi_from_cartesian_plane`. The voltage
    is the sum of Ex over the whole edges between the pin and the shell as
    the mesh fills them, not up to the drawn radii. The two H
    planes stand half a cell above the E planes of the same index, so the
    current belongs to that height.

    The plane probes must be on the same cross-section that
    :func:`build_coaxial_tem_plane_source_specs` injected on, i.e.
    ``plane_axial_index``.

    The ``current_sign`` is derived from the port's face direction. The
    raw azimuthal-loop integral ``2π·r·⟨H_φ⟩`` measures the line current
    flowing in the ``+ẑ`` direction; the standard ``V/I = +Z_TEM`` forward-
    wave convention requires this to align with the *forward* direction of
    the source. For ``face='top'`` the source emits in ``-z`` (pin extends
    into ``-z``), so ``current_sign = -1`` gives ``V/I = +Z_TEM`` for a
    clean forward wave; ``face='bottom'`` emits ``+z`` and uses
    ``current_sign = +1``. Without this, a power-wave S11 built from these
    phasors reads ``|S11| = 1/Γ`` instead of ``Γ`` for ``face='top'`` ports —
    same magnitude for lossless reflections but the wrong phase, and
    biased away from 1 by numerical asymmetries.
    """

    from rfx.model.coax_mesh import feed_mesh, transverse_coordinates
    from .coax_voltage import coax_voltage_weights
    mesh = feed_mesh(grid, port)
    _, direction, _, _, _, _ = _coaxial_port_geometry(mesh, port)
    current_sign = float(direction)

    _validate_coaxial_tem_geometry(port.pin_radius, port.outer_radius, eps_r=eps_r)
    shapes = [np.shape(plane) for plane in (ex_dft, ey_dft, hx_dft, hy_dft)]
    if len(set(shapes)) != 1:
        raise ValueError(f"ex_dft/ey_dft/hx_dft/hy_dft must have identical shapes, got {shapes}")
    u_nodes, v_nodes = (transverse_coordinates(mesh, axis, centres=False) for axis in (0, 1))
    u_centres, v_centres = (transverse_coordinates(mesh, axis, centres=True) for axis in (0, 1))

    def plane(samples, u, v, name):
        return _validate_plane_field(samples, u, v, name=name), u, v

    ex = plane(ex_dft, u_centres, v_nodes, "ex_dft")
    read = _coaxial_plane_vi(
        ex,
        plane(hx_dft, u_nodes, v_centres, "hx_dft"),
        plane(hy_dft, u_centres, v_nodes, "hy_dft"),
        center_u=float(port.position[0]),
        center_v=float(port.position[1]),
        inner_radius=float(port.pin_radius),
        outer_radius=float(port.outer_radius),
        eps_r=float(eps_r),
        radial_positions_m=(float(port.pin_radius), float(port.outer_radius)),
        current_sign=current_sign,
    )
    cells = coax_conductor_cells(mesh, port, float(port.outer_radius))[:, :, None]
    ladder = coax_voltage_weights(
        mesh, center_xy=port.position[:2], pec_cell_mask=np.broadcast_to(cells, mesh.shape),
        plane_index=plane_axial_index)
    i, j, length = map(np.asarray, zip(*ladder))
    radii = u_centres[i] - float(port.position[0])
    return read._replace(
        radial_positions_m=radii,
        vi=read.vi._replace(voltage=np.sum(ex[0][..., i, j] * length, axis=-1), radial_positions_m=radii))


STATUS_OK = 0
STATUS_NOT_PROPAGATING = 1
STATUS_GAMMA_OFF_LINE = 2
STATUS_OUT_OF_BAND = 3
STATUS_NOT_APPLICABLE_LOSSY = 4
COAX_STATUS_NAMES = {
    STATUS_OK: 'ok', STATUS_NOT_PROPAGATING: 'not_propagating',
    STATUS_GAMMA_OFF_LINE: 'gamma_off_line', STATUS_OUT_OF_BAND: 'out_of_band',
    STATUS_NOT_APPLICABLE_LOSSY: 'not_applicable_lossy',
}


class CoaxialLineReflection(NamedTuple):
    """Reflection at a coaxial reference plane from a multi-plane line scan.

    ``gamma`` is the matrix-pencil estimate of the complex propagation constant
    (rad/m, with a positive imaginary part = phase constant beta). ``reflection``
    is the complex reflection coefficient Gamma at ``reference_plane_m``.
    ``recurrence_residual`` is the single-TEM-mode cleanliness gate. It is
    NaN without distinct waves and zero for an exact travelling sequence.
    ``fit_residual`` is the relative two-wave least-squares residual.
    """

    gamma: complex
    reflection: complex
    recurrence_residual: float
    fit_residual: float
    forward_amp: complex
    backward_amp: complex
    propagating_ok: Any = True
    status_code: Any = STATUS_OK


def coaxial_line_plane_voltage(
    grid: Grid, ex_dft, ey_dft, *, center_xy: tuple[float, float],
    pin_radius: float = SMA_PIN_RADIUS, outer_radius: float = SMA_OUTER_RADIUS,
    eps_r: float = PTFE_EPS_R, pec_cell_mask=None, plane_index=None,
):
    """Sum whole Ex edges between realized conductor faces, preserving leading axes."""
    from .coax_voltage import coax_voltage_weights
    _require_coaxial_aperture(grid, (0, 1), center_xy, outer_radius)
    weights = coax_voltage_weights(grid, center_xy=center_xy,
                                   pec_cell_mask=pec_cell_mask, plane_index=plane_index)
    i, j, length = map(np.asarray, zip(*weights))
    return np.sum(np.asarray(ex_dft, dtype=np.complex128)[..., i, j] * length, axis=-1)


def coaxial_line_plane_voltage_jnp(
    grid: Grid, ex_dft, *, center_xy: tuple[float, float],
    pin_radius: float = SMA_PIN_RADIUS, outer_radius: float = SMA_OUTER_RADIUS,
    pec_cell_mask=None, plane_index=None,
):
    """Differentiable whole-edge voltage with the same concrete geometry as NumPy."""
    from .coax_voltage import coax_voltage_weights
    _require_coaxial_aperture(grid, (0, 1), center_xy, outer_radius)
    weights = coax_voltage_weights(grid, center_xy=center_xy,
                                   pec_cell_mask=pec_cell_mask, plane_index=plane_index)
    i, j, length = map(np.asarray, zip(*weights))
    ex = jnp.asarray(ex_dft)
    return jnp.sum(ex[..., i, j] * jnp.asarray(length, dtype=ex.real.dtype), axis=-1)


@jax.custom_jvp
def _coax_acosh(h):
    """Use the same complex branch for the coax fit and its derivative."""
    return jnp.arccosh(h)


@_coax_acosh.defjvp
def _coax_acosh_jvp(primals, tangents):
    """Differentiate cosh(a) = h on the branch selected by the primal."""
    (h,), (dh,) = primals, tangents
    a = _coax_acosh(h)
    return a, dh / jnp.sinh(a)


def two_waves_differ(h, eps):
    """Whether e^{+γΔ} and e^{-γΔ} differ by more than the rounding ``eps`` of the samples, for h = cosh(γΔ).

    They are equal where the planes lie a whole number of half wavelengths apart and at zero frequency.
    The samples then hold no split into two directions, and h² - 1 = sinh²(γΔ) is zero.
    """
    return abs(h * h - 1.0) > 8 * eps


@jax.jit
def _coax_endpoint(v, negative, lossy):
    """Measure d = ±cosh(γΔ) − 1 from differences before rounding the recurrence.

    Near either endpoint the two large sums in the recurrence agree to
    a few ulps. Subtract the repeated or alternating sample first, so
    the rank test on d(d+2) keeps those digits in the sample precision.
    Within 8 eps of ±1, recover the phase from d = 2 sinh²(z/2)
    without adding the endpoint back.
    """
    centre = v[1:-1]
    den = jnp.sum(jnp.abs(centre) ** 2)
    reference = jnp.where(negative, -centre, centre)
    difference = (v[:-2] - reference) + (v[2:] - reference)
    d = jnp.sum(difference * jnp.conj(reference)) / jnp.where(den > 0, 2 * den, 1.)
    propagating = (den > 0) & (lossy | (d.real <= 0))
    return d, propagating & (jnp.abs(d * (d + 2)) > 8 * jnp.finfo(v.dtype).eps)


def _recurrence_residual(v, p, den, propagating_ok, xp):
    """The misfit of the two neighbours of a plane, relative to their fitted sum or, where that is larger, to the plane's own voltage.

    A quarter wavelength apart on a lossless line the fitted sum vanishes and measures nothing.
    Without two distinct waves a recurrence cannot certify a TEM fit.
    """
    error = v[:-2] + v[2:] - p * v[1:-1]
    scale = xp.maximum(xp.abs(p), 1.) ** 2 * den
    valid = propagating_ok & (scale > 0)
    ratio = xp.sum(xp.abs(error) ** 2) / xp.where(valid, scale, 1.)
    residual = xp.where(ratio == 0., 0., xp.sqrt(xp.where(ratio == 0., 1., ratio)))
    return xp.where(valid, residual, xp.nan)


def _coaxial_line_reflection_jnp(
    z, plane_voltages, *, reference_plane_m, D, z0, load_below, lossy=False, _bin_ok=True
) -> CoaxialLineReflection:
    """``jax.numpy`` core of :func:`coaxial_line_reflection_from_plane_voltages`.

    Used for traced voltages and explicit JAX fits. The NumPy fit shares
    the rank decision at the sample precision.
    ``z`` / ``D`` / ``z0`` / ``load_below`` are static geometry
    (plain Python / NumPy) — only ``plane_voltages`` carries the tape. Singular
    points (all-zero field, zero incident wave) use double-``where`` so the
    gradient stays finite at a perfect match / null.
    """
    from .two_wave_fit import column_rounding, power_of_two_scale, two_wave_amplitudes
    V = jnp.asarray(plane_voltages)
    scale = power_of_two_scale(V)
    V = V / scale
    Vm, Vc, Vp = V[:-2], V[1:-1], V[2:]
    den = jnp.sum(jnp.abs(Vc) ** 2)
    safe_den = jnp.where(den > 0.0, den, 1.0)
    p = jnp.sum((Vm + Vp) * jnp.conj(Vc)) / safe_den
    h = p / 2.0 + 0j
    negative = h.real < 0
    d, prop_ok = _coax_endpoint(V, negative, lossy)
    prop_ok = prop_ok & _bin_ok
    near = prop_ok & (jnp.abs(d) <= 8 * jnp.finfo(V.dtype).eps)
    safe_h = jnp.where(prop_ok & ~near, h, 0.0 + 0j)

    def endpoint_phase(_):
        small = 2 * jnp.arcsinh(jnp.sqrt(jnp.where(near, d, 1.) * .5 + 0j))
        return jnp.where(negative, small.real + 1j * (jnp.pi - jnp.abs(small.imag)), small)

    gamma = jax.lax.cond(near, endpoint_phase, _coax_acosh, safe_h) / D
    gamma = jnp.where(jnp.imag(gamma) < 0.0, jnp.conj(gamma), gamma)
    rec_resid = _recurrence_residual(V, p, den, prop_ok, jnp)

    zc = jnp.asarray(z) - z0
    Phi = jnp.stack([jnp.exp(+gamma * zc), jnp.exp(-gamma * zc)], axis=1)
    AB = two_wave_amplitudes(Phi, V, column_rounding(jnp.abs(gamma) * jnp.abs(jnp.asarray(zc))))
    A, B = AB[0], AB[1]
    resid = jnp.matmul(Phi, AB, precision=HIGHEST) - V
    fit_sq = jnp.sum(jnp.abs(resid) ** 2)
    fit_ok = fit_sq > 0.0
    fit_num = jnp.where(fit_ok, jnp.sqrt(jnp.where(fit_ok, fit_sq, 1.0)), 0.0)
    power = jnp.sum(jnp.abs(V) ** 2)
    fit_resid = fit_num / jnp.sqrt(jnp.where(power > 0, power, 1.))

    zr = reference_plane_m - z0
    a_wave = A * jnp.exp(+gamma * zr)
    b_wave = B * jnp.exp(-gamma * zr)
    if load_below:
        v_inc, v_ref = a_wave, b_wave
    else:
        v_inc, v_ref = b_wave, a_wave
    inc_ok = prop_ok & (jnp.abs(v_inc) > 0.0)
    reflection = jnp.where(
        inc_ok, v_ref / jnp.where(inc_ok, v_inc, 1.0), jnp.asarray(jnp.nan + 1j * jnp.nan)
    )
    return CoaxialLineReflection(
        gamma=jnp.where(prop_ok, gamma, jnp.nan + 1j * jnp.nan),
        reflection=reflection,
        recurrence_residual=rec_resid,
        fit_residual=jnp.where(prop_ok, fit_resid, jnp.nan),
        forward_amp=jnp.where(prop_ok, v_inc * scale, jnp.nan + 1j * jnp.nan),
        backward_amp=jnp.where(prop_ok, v_ref * scale, jnp.nan + 1j * jnp.nan),
        propagating_ok=prop_ok,
        status_code=jnp.asarray(STATUS_NOT_APPLICABLE_LOSSY) if lossy else jnp.where(prop_ok, STATUS_OK, STATUS_NOT_PROPAGATING),
    )


def coaxial_line_reflection_from_plane_voltages(
    plane_positions_m,
    plane_voltages,
    *,
    reference_plane_m: float,
    spacing_rtol: float = 1e-6,
    _prefer_jnp: bool = False,
    lossy: bool = False,
    _bin_ok=True,
) -> CoaxialLineReflection:
    """Reflection coefficient from modal voltages at >=3 equally spaced planes.

    For a single TEM mode the modal voltage is a two-wave sum
    ``V(z) = A e^{+γz} + B e^{-γz}``. Equally spaced samples obey the recurrence
    ``V(z-Δ) + V(z+Δ) = 2 cosh(γΔ) V(z)``; a least-squares estimate of
    ``2 cosh(γΔ)`` over all interior planes gives the complex propagation
    constant ``γ`` directly from the field (β self-measured, no analytic input,
    Z0-free). ``A``/``B`` follow by least squares, and ``Γ`` is evaluated at
    ``reference_plane_m`` with the incident wave defined as the one travelling
    from the probe region toward the reference plane.

    Parameters
    ----------
    plane_positions_m : (N,) strictly increasing, EQUALLY spaced (N>=3).
    plane_voltages : (N,) complex modal voltages at those planes (one frequency).
    reference_plane_m : axial position at which Γ is reported (the load plane);
        may lie outside the probe span (the two-wave model is extrapolated).

    AD note
    -------
    ``Γ`` is differentiable w.r.t. the modal ``plane_voltages``: *traced* inputs
    (``jax.grad`` / ``jax.jit``) run a ``jax.numpy`` core
    (:func:`_coaxial_line_reflection_jnp`), while *concrete* inputs keep the
    NumPy (float64) fit. Both decide rank at the precision of the samples.
    Plane *positions* are static geometry. This is an
    ``extractor``-level AD property. The enclosing
    ``Simulation.compute_coaxial_line_reflection(..., eps_scale=...)`` method
    uses ``coaxial_line_plane_voltage_jnp`` and is checked end to end by
    ``tests/unit/autodiff/test_coax_end_to_end_ad.py``. This extractor is checked separately
    by
    ``tests/unit/autodiff/test_ad_surface_contract.py::test_coaxial_reflection_extraction_is_traceable``
    and ``tests/unit/sparams/test_coaxial_line_reflection.py``.

    The propagation constant is taken with a positive imaginary part, which assumes a passive line, so a wave growing along the line is reported with the sign of its attenuation constant reversed.
    """

    z = np.asarray(plane_positions_m, dtype=np.float64)
    if z.ndim != 1 or z.size < 3:
        raise ValueError("plane_positions_m must be 1-D with at least 3 planes")
    if np.shape(plane_voltages) != z.shape:
        raise ValueError(
            f"plane_voltages shape {np.shape(plane_voltages)} must match positions {z.shape}"
        )
    d = np.diff(z)
    if np.any(d <= 0.0):
        raise ValueError("plane_positions_m must be strictly increasing")
    D = float(d.mean())
    if np.any(np.abs(d - D) > spacing_rtol * D):
        raise ValueError("plane_positions_m must be equally spaced for the matrix pencil")
    z0 = float(z.mean())
    load_below = bool(reference_plane_m <= z0)

    if _prefer_jnp or isinstance(plane_voltages, jax.core.Tracer):
        return _coaxial_line_reflection_jnp(
            z, plane_voltages, reference_plane_m=float(reference_plane_m),
            D=D, z0=z0, load_below=load_below, lossy=lossy, _bin_ok=_bin_ok,
        )

    samples = np.asarray(plane_voltages)
    sample_type = np.result_type(samples.dtype, np.complex64)
    V = samples.astype(np.complex128)

    Vm, Vc, Vp = V[:-2], V[1:-1], V[2:]
    den = float(np.sum(np.abs(Vc) ** 2))
    p = np.sum((Vm + Vp) * np.conj(Vc)) / np.where(den > 0.0, den, 1.0)
    h = p / 2.0 + 0j
    if sample_type == np.complex64 or jax.config.x64_enabled:
        from .two_wave_fit import power_of_two_scale
        with jax.ensure_compile_time_eval():
            v = jnp.asarray(samples, dtype=sample_type)
            prop_ok = bool(_coax_endpoint(v / power_of_two_scale(v), h.real < 0, lossy)[1])
    else:
        prop_ok = den > 0 and (lossy or abs(h.real) <= 1) and bool(two_waves_differ(h, np.finfo(sample_type).eps))
    prop_ok = bool(prop_ok and _bin_ok)
    safe_h = np.where(prop_ok, h, 0.0 + 0j)
    gamma = np.arccosh(safe_h) / D
    if np.imag(gamma) < 0.0:
        gamma = np.conj(gamma)
    rec_resid = float(_recurrence_residual(V, p, den, prop_ok, np))

    Phi = np.stack([np.exp(+gamma * (z - z0)), np.exp(-gamma * (z - z0))], axis=1)
    AB, *_ = np.linalg.lstsq(Phi, V, rcond=None)
    A, B = complex(AB[0]), complex(AB[1])
    fit_resid = float(np.linalg.norm(Phi @ AB - V) / np.linalg.norm(V)) if prop_ok else np.nan

    zr = float(reference_plane_m) - z0
    a_wave = A * np.exp(+gamma * zr)
    b_wave = B * np.exp(-gamma * zr)
    if load_below:
        v_inc, v_ref = a_wave, b_wave
    else:
        v_inc, v_ref = b_wave, a_wave
    safe_inc = np.where(prop_ok and abs(v_inc) > 0.0, v_inc, 1.0 + 0j)
    reflection = np.where(prop_ok and abs(v_inc) > 0.0, v_ref / safe_inc, complex(np.nan, np.nan))
    return CoaxialLineReflection(
        gamma=complex(gamma) if prop_ok else complex(np.nan, np.nan),
        reflection=complex(reflection),
        recurrence_residual=rec_resid,
        fit_residual=fit_resid if prop_ok else float('nan'),
        forward_amp=complex(np.where(prop_ok, v_inc, complex(np.nan, np.nan))),
        backward_amp=complex(np.where(prop_ok, v_ref, complex(np.nan, np.nan))),
        propagating_ok=prop_ok,
        status_code=STATUS_NOT_APPLICABLE_LOSSY if lossy else STATUS_OK if prop_ok else STATUS_NOT_PROPAGATING,
    )


class TwoPortWaveSolve(NamedTuple):
    """Result of :func:`solve_two_port_from_wave_amplitudes`.

    ``s_params`` has shape ``(2, 2, n_freqs)`` with ``S[j, i]`` the response at
    port *j* when driving port *i*. ``cond_a`` is the per-frequency 2-norm
    condition number of the incident-wave matrix that was inverted.

    ``cond_a`` bounds DEGENERACY of the two drives — it is not a reliability
    score. It is blind to a systematic incident/outgoing mislabel (stays ~40 on
    a defect that puts ``|S21|`` at 16), and it does not bound accuracy either,
    since it multiplies whatever noise rides on the caller's amplitudes. See
    ``solve_two_port_from_wave_amplitudes`` for the full witness/blind-spot
    table; passivity is the required downstream check.
    """

    s_params: np.ndarray
    cond_a: np.ndarray


def _independent_drives(a, xp):
    """For two unit columns the Frobenius condition is 2/|det|. Require it below 1/(2 eps)."""
    from rfx.core.scale import over_power_of_two
    (a,), _ = over_power_of_two(a, axis=-2, xp=xp)
    norms = xp.sqrt(xp.sum(xp.abs(a) ** 2, axis=-2))
    det = a[..., 0, 0] * a[..., 1, 1] - a[..., 0, 1] * a[..., 1, 0]
    return xp.abs(det) > 4 * xp.finfo(a.dtype).eps * norms[..., 0] * norms[..., 1]


def _solve_two_port_from_wave_amplitudes_jnp(a_inc, b_out) -> TwoPortWaveSolve:
    """Solve each full-rank slice, replacing refused A/B before inversion and conditioning.

    Refused slices expose complex NaN S and NaN condition numbers. Their
    surrogate identity and zero matrices prevent invalid derivatives.
    """
    a = jnp.asarray(a_inc)
    b = jnp.asarray(b_out)
    if a.shape != b.shape:
        raise ValueError(
            f"a_inc and b_out must have the same shape, got {a.shape} vs {b.shape}."
        )
    if a.ndim != 3 or a.shape[0] != 2 or a.shape[1] != 2:
        raise ValueError(
            "a_inc/b_out must have shape (2, 2, n_freqs) indexed "
            f"[measured_port, driven_port, freq]; got {a.shape}."
        )
    A = jnp.moveaxis(a, -1, 0)
    B = jnp.moveaxis(b, -1, 0)
    bin_ok = jnp.all(jnp.isfinite(A) & jnp.isfinite(B), axis=(-2, -1))
    one = jnp.eye(2, dtype=A.dtype)
    fixed = jax.lax.stop_gradient(jnp.where(bin_ok[:, None, None], A, one))
    bin_ok &= _independent_drives(fixed, jnp)
    safe_a = jnp.where(bin_ok[:, None, None], A, one)
    safe_b = jnp.where(bin_ok[:, None, None], B, 0.0)
    s = jnp.matmul(safe_b, complex_inv(safe_a), precision=HIGHEST)
    s = jnp.where(bin_ok[:, None, None], s, jnp.nan + 1j * jnp.nan)
    cond_a = jnp.where(bin_ok, jnp.linalg.cond(safe_a), jnp.nan)
    return TwoPortWaveSolve(s_params=jnp.moveaxis(s, 0, -1), cond_a=cond_a)


def solve_two_port_from_wave_amplitudes(
    a_inc: np.ndarray,
    b_out: np.ndarray,
    *,
    cond_warn: float = 1.0e3,
    _prefer_jnp: bool = False,
) -> TwoPortWaveSolve:
    """Two-drive 2x2 S-matrix solve from measured wave amplitudes.

    Parameters
    ----------
    a_inc, b_out : (2, 2, n_freqs) complex
        ``a_inc[j, i]`` / ``b_out[j, i]`` are the incident / outgoing wave
        amplitudes measured AT port ``j`` during the run that DRIVES port ``i``,
        both referred to port ``j``'s own reference plane.
    cond_warn : float
        Emit a warning when the incident matrix's condition number exceeds this
        at any frequency. The solve is returned unless the drive columns
        are dependent to sample precision, in which case S is NaN.

        **This threshold flags DEGENERACY, not accuracy, and a value below it
        is not a reliability certificate.** The recovered ``S`` inherits the
        caller's amplitude-measurement noise amplified by ``cond(A)``: measured
        on this solve, a 1e-4 relative perturbation of ``A`` gives ~1.3e-3
        relative error in ``S`` at ``cond = 19`` and ~1.3e-2 at ``cond = 199``,
        both far below this default. Bounding that is the caller's job, because
        only the caller knows its own noise floor.

    Returns
    -------
    TwoPortWaveSolve

    Notes
    -----
    Why a two-DRIVE solve rather than the obvious ``S[j, i] = b_j / a_i``:
    that ratio silently assumes the non-driven port receives nothing, so a
    terminator reflection ``Gamma_t`` lands entirely in the reported ``S11``.
    On a through line this makes ``|1 + S11 - S21| = |Gamma_t|`` exactly — a
    floor of 0.08 with rfx's validated matched terminator
    (``tests/unit/sparams/test_coaxial_line_reflection.py`` asserts ``|Gamma| < 0.08``),
    independent of how good the implementation is.

    Both drives together give four equations in four unknowns::

        A = [[a1(1), a1(2)],        B = [[b1(1), b1(2)],
             [a2(1), a2(2)]]             [b2(1), b2(2)]]

        S = B @ inv(A)

    which needs no assumption about the terminator at all — the non-driven
    port's incident wave is one of the measured inputs. Measured: the recovered
    ``|S21|`` stays exact to ~1e-13 for terminator reflections up to
    ``|Gamma_t| = 0.5``. For an ideal planted through line the conditioning has
    the closed form ``cond(A) = (1+|Gamma_t|)/(1-|Gamma_t|)``, i.e. exactly 3.0
    at ``|Gamma_t| = 0.5``; a run through the production extractor at 12 GHz
    (where propagation phase enters) measured 2.4 for the same terminator.
    Either way the matrix is nowhere near singular, which is why no terminator
    improvement is a prerequisite for the two-port wave solve.

    This function is pure linear algebra on amplitudes someone else measured.
    It cannot detect a mis-measured amplitude — that is what the reciprocity
    and analytic-DUT checks around it are for.

    **What reciprocity around this solve can and cannot catch.** Any per-port
    factor ``c`` applied to both ``a`` and ``b`` at one port is the similarity
    ``S -> D S D^-1`` with ``D = diag(1, c)``, which sends ``S21 -> c*S21``
    and ``S12 -> S12/c``:

    * ``|c| != 1`` (an amplitude-calibration error) moves the ratio
      ``|S21|/|S12|`` by ``c^2`` — reciprocity SEES it, including a 5% error.
    * ``|c| == 1`` (a wave-split sign flip, or a reference-plane shift) leaves
      both magnitudes untouched — reciprocity is structurally BLIND to it.

    **And one more family, non-diagonal, that neither local witness sees.**
    Mislabelling incident vs outgoing at one port CONSISTENTLY (i.e. on both
    drives — what an actual wiring bug looks like, as opposed to a one-off) is
    ``S' = N M^-1`` with ``M = [[1,0],[S21,S22]]`` and ``N = [[S11,S12],[0,1]]``,
    giving ``S'21 = -S21/S22`` and ``S'12 = S12/S22``. Those share a magnitude,
    so reciprocity is exactly blind to it, and ``cond(A)`` stays small (measured
    40.8 on an asymmetric DUT, 4% of the default ``cond_warn``) so the
    degeneracy guard is silent as well. What DOES catch it is **passivity**:
    ``S'22 = 1/S22`` explodes for any well-matched passive DUT (measured
    ``|S22'| = 32.8``, column power 317 against a passive limit of 1).
    **Anything built on this solve must
    therefore route its result through the repo's passivity self-check** —
    that check is not optional decoration here, it is the only handle on this
    defect family.

    Note that a symmetric fixture hides this: a through line (``S22 = 0``) or a
    shunt element (``S11 = S22``) makes ``M`` singular, so the defect collapses
    and appears "caught" by accident. Discriminating it needs an ASYMMETRIC DUT.

    All three families are pinned in ``tests/unit/sparams/test_coax_two_port_smatrix.py``.

    AD note
    -------
    ``S`` is differentiable w.r.t. traced wave amplitudes (``jax.grad`` /
    ``jax.jit``): a ``jax.numpy`` core computes ``S = B @ inv(A)`` per
    frequency, batched (:func:`_solve_two_port_from_wave_amplitudes_jnp`),
    while concrete inputs use NumPy and warn for ill-conditioned drives.
    Reached by ``Simulation.compute_coaxial_two_port(...,
    eps_scale=...)`` via :func:`rfx.api._sparams._assemble_coaxial_two_port_from_voltages`.

    ``_prefer_jnp`` forces the jnp core even for CONCRETE inputs — used by
    the ``eps_scale`` path so a concrete FD probe (``eps_scale`` provided but
    not under ``jax.grad``) still routes through this SAME jnp core rather
    than silently falling back to this NumPy path (mirrors
    ``coaxial_line_reflection_from_plane_voltages``'s own ``_prefer_jnp``,
    because an AD-vs-FD comparator must hit the
    identical branch on both sides, not two functions that merely agree in
    the well-conditioned case).
    """
    if (
        _prefer_jnp
        or isinstance(a_inc, jax.core.Tracer)
        or isinstance(b_out, jax.core.Tracer)
    ):
        return _solve_two_port_from_wave_amplitudes_jnp(a_inc, b_out)

    a = np.asarray(a_inc, dtype=np.complex128)
    b = np.asarray(b_out, dtype=np.complex128)
    if a.shape != b.shape:
        raise ValueError(
            f"a_inc and b_out must have the same shape, got {a.shape} vs {b.shape}."
        )
    if a.ndim != 3 or a.shape[0] != 2 or a.shape[1] != 2:
        raise ValueError(
            "a_inc/b_out must have shape (2, 2, n_freqs) indexed "
            f"[measured_port, driven_port, freq]; got {a.shape}."
        )
    n_f = int(a.shape[2])
    s = np.full((2, 2, n_f), np.nan + 1j * np.nan, dtype=np.complex128)
    cond = np.full(n_f, np.inf, dtype=np.float64)
    for k in range(n_f):
        A = a[:, :, k]
        B = b[:, :, k]
        if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
            cond[k] = np.nan
            continue
        cond[k] = float(np.linalg.cond(A))
        if not np.isfinite(cond[k]) or not _independent_drives(np.asarray(a_inc)[:, :, k], np):
            continue
        try:
            s[:, :, k] = B @ np.linalg.inv(A)
        except np.linalg.LinAlgError:
            pass
    bad = int(np.sum(~np.isfinite(cond) | (cond > float(cond_warn))))
    if bad:
        import warnings as _w

        _w.warn(
            f"solve_two_port_from_wave_amplitudes: the two drives are nearly "
            f"linearly dependent at {bad}/{n_f} "
            f"frequencies (cond > {cond_warn:g}; worst {np.nanmax(cond):.3g}) "
            "— usually both ports seeing essentially the same field, e.g. a "
            "symmetric structure driven identically, or one drive that failed "
            "to excite. S at those bins is degenerate. NOTE this threshold "
            "flags DEGENERACY only: cond below it is NOT a reliability "
            "certificate, because cond(A) also multiplies whatever noise is on "
            "the measured amplitudes (~1.3e-2 relative error in S from 1e-4 "
            "noise at cond=199, which never trips this warning).", AccuracyWarning,
            stacklevel=2,
        )
    return TwoPortWaveSolve(s_params=s, cond_a=cond)
